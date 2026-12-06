"""Lower a checked integer reduction subset to a block with SSA operands and a yield."""
import ast
from dataclasses import dataclass
from .composition_model import endpoint_delta


def require(condition, message="Outside the counted integer reduction subset"):
    if not condition:
        raise ValueError(message)


def py_expr(e):
    if isinstance(e, ast.Name):
        return e.id
    if isinstance(e, ast.Constant) and type(e.value) is int:
        return e.value
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub) and isinstance(e.operand, ast.Constant):
        return -py_expr(e.operand)
    require(isinstance(e, ast.BinOp))
    token = ast.unparse(ast.BinOp(ast.Name("x", ast.Load()), e.op, ast.Name("y", ast.Load()))).split()[1]
    return token, py_expr(e.left), py_expr(e.right)


def py_assign(s):
    if isinstance(s, ast.AugAssign):
        require(isinstance(s.target, ast.Name))
        return s.target.id, py_expr(ast.BinOp(s.target,s.op,s.value))
    require(isinstance(s, ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0], ast.Name))
    return s.targets[0].id, py_expr(s.value)


@dataclass(frozen=True)
class Branch:
    guard: tuple
    yes: tuple
    no: tuple


COMPARISONS = {"<", "<=", "==", "!=", ">=", ">"}


def py_statement(node):
    if not isinstance(node, ast.If):
        return py_assign(node)
    test = node.test
    require(isinstance(test, ast.Compare) and len(test.ops) == 1)
    symbol = ast.unparse(ast.Compare(ast.Name("x",ast.Load()), test.ops, [ast.Name("y",ast.Load())])).split()[1]
    require(symbol in COMPARISONS)
    return Branch((symbol, py_expr(test.left), py_expr(test.comparators[0])),
                  tuple(map(py_statement, node.body)), tuple(map(py_statement, node.orelse)))


def python_region(source):
    nodes = ast.parse(source).body
    require(len(nodes)>=2)
    initializers, loop, output = nodes[:-2], nodes[-2], nodes[-1]
    require(isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and not loop.orelse)
    r = loop.iter
    require(isinstance(r,ast.Call) and isinstance(r.func,ast.Name) and r.func.id=="range" and len(r.args)==2 and not r.keywords)
    require(isinstance(output,ast.Expr) and isinstance(output.value,ast.Call))
    call = output.value
    require(isinstance(call.func,ast.Name) and call.func.id=="print" and len(call.args)==1 and not call.keywords)
    return ([py_assign(s) for s in initializers], loop.target.id, py_expr(r.args[0]), py_expr(r.args[1]), "range",
            [py_statement(s) for s in loop.body], py_expr(call.args[0]))


def java_region(source):
    import javalang
    from javalang import tree as j
    # Snippets are the body of a void method taking one int named n.
    unit = javalang.parse.parse("class C {static void f(int n){\n"+source+"\n}}")
    body = unit.types[0].methods[0].body
    require(len(body)>=2)

    def expr(e):
        require(not getattr(e,"selectors",None) and not getattr(e,"postfix_operators",None))
        if isinstance(e,j.Literal):
            require(e.value.isdecimal() and (e.value=="0" or not e.value.startswith("0")))
            require(e.prefix_operators in ([],["-"]))
            return int(e.value)*(-1 if e.prefix_operators else 1)
        require(not getattr(e,"prefix_operators",None))
        if isinstance(e,j.MemberReference):
            require(not e.qualifier)
            return e.member
        require(isinstance(e,j.BinaryOperation))
        return e.operator,expr(e.operandl),expr(e.operandr)

    def declaration(s):
        require(isinstance(s,(j.LocalVariableDeclaration,j.VariableDeclaration)) and
                s.type.name=="int" and not s.type.dimensions and len(s.declarators)==1 and not s.modifiers)
        d=s.declarators[0]
        require(not d.dimensions)
        return d.name,expr(d.initializer)

    initializers,loop,out=body[:-2],body[-2],body[-1]
    require(isinstance(loop,j.ForStatement) and isinstance(loop.control,j.ForControl) and isinstance(loop.body,j.BlockStatement))
    ctl=loop.control
    index,start=declaration(ctl.init)
    cond=ctl.condition
    require(isinstance(cond,j.BinaryOperation) and expr(cond.operandl)==index and cond.operator in ("<","<="))
    require(len(ctl.update)==1 and isinstance(ctl.update[0],j.MemberReference) and
            ctl.update[0].member==index and ctl.update[0].postfix_operators==["++"] and not ctl.update[0].qualifier)
    initial=[declaration(s) for s in initializers]
    declared={index,"n",*(key for key,_ in initial)}
    require(len(declared)==len(initial)+2)
    def statement(stmt, local):
        if isinstance(stmt, j.IfStatement):
            guard = stmt.condition
            require(isinstance(guard, j.BinaryOperation) and guard.operator in COMPARISONS
                    and not getattr(guard, "prefix_operators", None)
                    and not getattr(guard, "postfix_operators", None))
            def arm(part):
                if part is None:
                    return ()
                items = part.statements if isinstance(part, j.BlockStatement) else [part]
                scope = local.copy()
                require(not any(isinstance(s,j.LocalVariableDeclaration) for s in items),
                        "Branch-local declarations outside this subset")
                return tuple(statement(s, scope) for s in items)
            return Branch((guard.operator, expr(guard.operandl), expr(guard.operandr)),
                          arm(stmt.then_statement), arm(stmt.else_statement))
        if isinstance(stmt,j.LocalVariableDeclaration):
            key,value=declaration(stmt)
            require(key not in local)
            local.add(key)
        else:
            require(isinstance(stmt,j.StatementExpression) and isinstance(stmt.expression,j.Assignment))
            a=stmt.expression
            key,value=expr(a.expressionl),expr(a.value)
            require(isinstance(key,str) and key in local and a.type in ("=","+=","-=","*="))
            if a.type!="=":
                value=(a.type[:-1],key,value)
        return key,value
    updates = [statement(stmt, declared) for stmt in loop.body.statements]
    require(isinstance(out,j.StatementExpression) and isinstance(out.expression,j.MethodInvocation))
    call=out.expression
    require(call.member=="println" and call.qualifier=="System.out" and len(call.arguments)==1 and not call.selectors)
    return initial, index,start,expr(cond.operandr),cond.operator,updates,expr(call.arguments[0])


@dataclass(frozen=True)
class Block:
    # Each operand refers to an integer argument or an earlier operation result.
    ops: tuple
    result: int

    def run(self, args, model):
        values=list(args)
        for op in self.ops:
            value = op[1] if op[0]=="const" else model.evaluate(op[1],values[op[2]],values[op[3]])
            values.append(checked(value))
        return values[self.result]


def checked(n):
    require(type(n) is int and -(2**31)<=n<2**31,"Shared signed i32 domain exceeded")
    return n


def block(names, statements, result, model):
    ids={key:i for i,key in enumerate(names)}
    ops=[]
    def emit(e):
        if isinstance(e,str):
            require(e in ids, f"Unknown or out-of-scope name {e}")
            return ids[e]
        if type(e) is int:
            op=("const",checked(e))
        else:
            symbol,left,right=e
            op=("apply",model.vector(symbol),emit(left),emit(right))
        ops.append(op)
        return len(names)+len(ops)-1
    for key,e in statements:
        ids[key]=emit(e)
    ret=emit(result)
    return Block(tuple(ops),ret)


@dataclass(frozen=True)
class Reduction:
    init: Block
    start: Block
    stop: Block
    delta: int
    body: Block

    def run(self,n,model):
        checked(n)
        carried=self.init.run([n],model)
        start=self.start.run([n],model)
        stop=checked(self.stop.run([n],model)+self.delta)
        require(stop-start<=10000,"Iteration limit exceeded")
        for index in range(start,stop):
            carried=self.body.run([n,index,carried],model)
        return carried


def lower(source,language,model):
    require(language in ("Python","Java"))
    initializers,index,start,stop,form,body,out=(python_region if language=="Python" else java_region)(source)
    require(len(initializers)==1)
    acc,initial=initializers[0]
    require(not any(isinstance(stmt, Branch) for stmt in body), "Use compile_region for branches")
    require(len({acc,index,"n"})==3 and out==acc and all(k not in (index,"n") for k,_ in body))
    if language=="Python":
        require(all(k not in {"print","range"} for k in [acc,index,*[key for key,_ in body]]))
    return Reduction(block(["n"],[],initial,model),block(["n"],[],start,model),
                     block(["n"],[],stop,model),endpoint_delta(form),
                     block(["n",index,acc],body,acc,model))
