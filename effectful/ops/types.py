import abc
import collections.abc
import functools
import inspect
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from typing import (
    Any,
    Concatenate,
    Protocol,
    _ProtocolMeta,
    overload,
    runtime_checkable,
)

if typing.TYPE_CHECKING:

    class _DefineCallable(Protocol):
        """The type of Operation.define once bound to a class."""

        @overload
        def __call__[T](
            self, default: type[T], *, name: str | None = None
        ) -> "Operation[[], T]": ...
        @overload
        def __call__[**P, T](  # type: ignore[overload-overlap]
            self, default: "staticmethod[P, T]", *, name: str | None = None
        ) -> "_StaticMethodOperationDescriptor[Operation[P, T]]": ...
        @overload
        def __call__[T](
            self,
            default: "functools.singledispatchmethod[T]",
            *,
            name: str | None = None,
        ) -> "Operation[Concatenate[Any, ...], T]": ...
        @overload
        def __call__(
            self, default: property, *, name: str | None = None
        ) -> "_PropertyOperationDescriptor": ...
        @overload
        def __call__[**P, T](
            self, default: Callable[P, T], *, name: str | None = None
        ) -> "Operation[P, T]": ...
        @overload
        def __call__[S, **P, T](
            self, default: "classmethod[S, P, T]", *, name: str | None = None
        ) -> "_ClassMethodOpDescriptor[S, P, T, Operation[P, T]]": ...

    class _StaticMethodOperationDescriptor[O: "Operation"](Protocol):
        """A static method operation, which yields an unbound operation on access."""

        __name__: str
        __qualname__: str

        @property
        def __func__(self) -> O: ...

        def __get__(self, instance: object, owner: type | None = None) -> O: ...

    class _SingleDispatchDefine(functools.singledispatchmethod):
        """singledispatchmethod with a signature-preserving __get__."""

        def __get__(self, obj: Any, cls: type | None = None) -> "_DefineCallable": ...

else:
    _SingleDispatchDefine = functools.singledispatchmethod


class NotHandled(Exception):
    """Raised by an operation when the operation should remain unhandled."""

    pass


class _CustomSingleDispatchCallable[**P, **Q, S, T]:
    def __init__(
        self, func: Callable[Concatenate[Callable[[type], Callable[Q, S]], P], T]
    ):
        self.func = func
        self._registry = functools.singledispatch(func)
        self.__signature__ = inspect.signature(functools.partial(func, None))  # type: ignore[arg-type]
        functools.update_wrapper(self, func)

    @property
    def dispatch(self):
        return self._registry.dispatch

    @property
    def register(self):
        return self._registry.register

    def __call__(self, /, *args: P.args, **kwargs: P.kwargs) -> T:
        return self.func(self.dispatch, *args, **kwargs)


if typing.TYPE_CHECKING:
    _GenericClassMethod = classmethod
else:
    # classmethod is generic in typeshed but not subscriptable at runtime.
    class _GenericClassMethod(classmethod):
        __class_getitem__ = classmethod(types.GenericAlias)


class _ClassMethodOpDescriptor[S, **P, T, O: "Operation[..., Any]"](
    _GenericClassMethod[S, P, T]
):
    """A class method operation, which yields an operation bound to ``S`` on access."""

    def __init__(
        self,
        define: Callable[[Callable[P, T]], O],
        f: Callable[Concatenate[type[S], P], T],
    ):
        super().__init__(f)
        self._define = define

    def __set_name__(self, owner: type, name: str) -> None:
        assert not hasattr(self, "_name_on_owner"), "should only be called once"
        self._name_on_owner = f"_descriptorop_{name}"

    @overload
    def __get__(self, instance: S, owner: type[S] | None = None) -> O: ...

    @overload
    def __get__(self, instance: None, owner: type[S]) -> O: ...

    def __get__(self, instance: Any, owner: type | None = None) -> O:
        owner = owner if owner is not None else type(instance)
        try:
            return owner.__dict__[self._name_on_owner]
        except KeyError:
            bound_op = self._define(super().__get__(instance, owner))
            setattr(owner, self._name_on_owner, bound_op)
            return bound_op


class _PropertyOperationDescriptor(property):
    """Expose a property's getter operation on the class and its value on instances."""

    def __get__(self, instance, owner=None):
        if instance is None:
            return self.fget
        return super().__get__(instance, owner)

    def getter(self, fget):
        return type(self)(Operation.define(fget), self.fset, self.fdel, self.__doc__)


INSTANCE_OP_PREFIX = "__instanceop"


class Operation[**Q, V]:
    """An abstract class representing an effect that can be implemented by an effect handler.

    .. note::

       Do not instantiate :class:`Operation` directly. Instead, use
       :func:`define` to define operations.

    """

    __name__: str
    __default__: Callable[Q, V]
    __apply__: typing.ClassVar["_ApplyOperation"]

    def __init__(self, default: Callable[Q, V], name: str | None = None):
        functools.update_wrapper(self, default)
        # update_wrapper copies the wrapped callable's __dict__,
        #   clear any cached_property values that may have been copied
        for klass in type(self).__mro__:
            for var, val in vars(klass).items():
                if isinstance(val, functools.cached_property):
                    self.__dict__.pop(var, None)

        self.__default__ = default
        self.__name__ = name or default.__name__

    @functools.cached_property
    def __signature__(self):
        # Resolve forward references (e.g. -> "MyClass") using the
        # default function's __globals__.  This handles module-level
        # forward refs; local forward refs will raise NameError.
        # Python 3.14's annotationlib.get_annotations(format=FORWARDREF)
        # could resolve local refs too via PEP 649 __annotate__ functions.
        annots = typing.get_type_hints(self.__default__, include_extras=True)
        sig = inspect.signature(self.__default__)
        updated_params = [
            p.replace(annotation=annots[p.name]) if p.name in annots else p
            for p in sig.parameters.values()
        ]
        updated_ret = annots.get("return", sig.return_annotation)
        return sig.replace(parameters=updated_params, return_annotation=updated_ret)

    def __eq__(self, other):
        if not isinstance(other, Operation):
            return NotImplemented
        return self is other

    def __lt__(self, other):
        if not isinstance(other, Operation):
            return NotImplemented
        return id(self) < id(other)

    def __gt__(self, other):
        if not isinstance(other, Operation):
            return NotImplemented
        return id(self) > id(other)

    def __le__(self, other):
        if not isinstance(other, Operation):
            return NotImplemented
        return id(self) <= id(other)

    def __ge__(self, other):
        if not isinstance(other, Operation):
            return NotImplemented
        return id(self) >= id(other)

    def __hash__(self):
        return hash(self.__default__)

    @_SingleDispatchDefine
    @classmethod
    def define[**P, T](
        cls: type[typing.Self], default: Callable[P, T], *, name: str | None = None
    ) -> typing.Self:
        """Creates a fresh :class:`Operation`.

        :param t: May be a type, callable, or :class:`Operation`. If a type, the
                  operation will have no arguments and return the type. If a
                  callable, the operation will have the same signature as the
                  callable, but with no default rule. If an operation, the
                  operation will be a distinct copy of the operation.
        :param name: Optional name for the operation.
        :returns: A fresh operation.

        .. note::

          The result of :func:`Operation.define` is always fresh (i.e.
          ``Operation.define(f) != Operation.define(f)``).

        **Example usage**:

        * Defining an operation:

          This example defines an operation that selects one of two integers:

          >>> @Operation.define
          ... def select(x: int, y: int) -> int:
          ...     return x

          The operation can be called like a regular function. By default,
          ``select`` returns the first argument:

          >>> select(1, 2)
          1

          We can change its behavior by installing a ``select`` handler:

          >>> from effectful.ops.semantics import handler
          >>> with handler({select: lambda x, y: y}):
          ...     print(select(1, 2))
          2

        * Defining an operation with no default rule:

          We can use :func:`Operation.define` and the :exc:`NotHandled`
          exception to define an operation with no default rule:

          >>> @Operation.define
          ... def add(x: int, y: int) -> int:
          ...     raise NotHandled
          >>> print(str(add(1, 2)))
          add(1, 2)

          When an operation has no default rule, the free rule is used instead,
          which constructs a term of the operation applied to its arguments.
          This feature can be used to conveniently define the syntax of a
          domain-specific language.

        * Defining effectful properties:

          Put ``define`` outside ``property``. Class access exposes the getter
          operation for handling; instance access evaluates it. Setters and
          deleters retain their ordinary property behavior.

          >>> class Box:
          ...     @Operation.define
          ...     @property
          ...     def value(self) -> int:
          ...         return 1
          >>> Box().value
          1
          >>> with handler({Box.value: lambda instance: 2}):
          ...     print(Box().value)
          2

        * Defining free variables:

          Passing :func:`Operation.define` a type creates a free variable.

          >>> from effectful.ops.semantics import evaluate
          >>> x = Operation.define(int, name='x')
          >>> y = x() + 1

          ``y`` is free in ``x``, so it is not fully evaluated:

          >>> print(str(y))
          __add__(x(), 1)

          We bind ``x`` by installing a handler for it:

          >>> with handler({x: lambda: 2}):
          ...     print(evaluate(y))
          3

          .. note::

            Because the result of :func:`Operation.define` is always fresh, it's
            important to be careful with variable identity.

            Two operations with the same name that come from different calls to
            ``Operation.define`` are not equal:

            >>> x1 = Operation.define(int, name='x')
            >>> x2 = Operation.define(int, name='x')
            >>> x1 == x2
            False

            This means that to correctly bind a variable, you must use the same
            operation object. In this example, ``scale`` returns a term with a
            free variable ``x``:

            >>> x = Operation.define(float, name='x')
            >>> def scale(a: float) -> float:
            ...     return x() * a

            Binding the variable ``x`` as follows does not work:

            >>> term = scale(3.0)
            >>> fresh_x = Operation.define(float, name='x')
            >>> with handler({fresh_x: lambda: 2.0}):
            ...     print(str(evaluate(term)))
            __mul__(x(), 3.0)

            Only the original operation object will work:

            >>> from effectful.ops.semantics import fvsof
            >>> with handler({x: lambda: 2.0}):
            ...     print(evaluate(term))
            6.0

        * Defining a fresh :class:`Operation`:

          Passing :func:`Operation.define` an :class:`Operation` creates a fresh
          operation with the same name and signature, but no default rule.

          >>> fresh_select = Operation.define(select)
          >>> print(str(fresh_select(1, 2)))
          select(1, 2)

          The new operation is distinct from the original:

          >>> with handler({select: lambda x, y: y}):
          ...     print(select(1, 2), fresh_select(1, 2))
          2 select(1, 2)

          >>> with handler({fresh_select: lambda x, y: y}):
          ...     print(select(1, 2), fresh_select(1, 2))
          1 2

        """
        raise NotImplementedError

    @define.register(typing.cast(type, collections.abc.Callable))
    @classmethod
    def _define_callable[**P, T](
        cls, t: Callable[P, T], *, name: str | None = None
    ) -> "Operation[P, T]":
        if isinstance(t, Operation):

            @functools.wraps(t)
            def func(*args, **kwargs):
                raise NotHandled

            op = cls.define(func, name=name)
        else:
            op = cls(t, name=name)  # type: ignore[arg-type]

        return op  # type: ignore[return-value]

    @define.register(type)
    @define.register(typing.cast(type, types.GenericAlias))
    @define.register(typing.cast(type, typing._GenericAlias))  # type: ignore[attr-defined]
    @define.register(typing.cast(type, types.UnionType))
    @classmethod
    def _define_type[T](cls, t: type[T], **kwargs) -> "Operation[[], T]":
        def func():
            raise NotHandled

        func.__signature__ = inspect.Signature(return_annotation=t)  # type: ignore[attr-defined]
        func.__name__ = t.__name__
        return typing.cast(Operation[[], T], cls.define(func, **kwargs))

    @define.register(types.BuiltinFunctionType)
    @classmethod
    def _define_builtinfunctiontype[**P, T](
        cls, t: Callable[P, T], **kwargs
    ) -> "Operation[P, T]":
        @functools.wraps(t)
        def func(*args, **kwargs):
            from effectful.ops.semantics import fvsof

            if not fvsof((args, kwargs)):
                return t(*args, **kwargs)
            else:
                raise NotHandled

        return typing.cast(Operation[P, T], cls.define(func, **kwargs))

    @define.register(staticmethod)
    @classmethod
    def _define_staticmethod[**P, T](cls, t: "staticmethod[P, T]", **kwargs):
        return staticmethod(cls.define(t.__func__, **kwargs))

    @define.register(classmethod)
    @classmethod
    def _define_classmethod(cls, default, **kwargs):
        return _ClassMethodOpDescriptor(cls.define, default.__func__)

    @define.register(property)
    @classmethod
    def _define_property(cls, default: property, **kwargs):
        if default.fget is None:
            raise TypeError("An operation property requires a getter")
        return _PropertyOperationDescriptor(
            cls.define(default.fget, **kwargs),
            default.fset,
            default.fdel,
            default.__doc__,
        )

    @define.register(functools.singledispatchmethod)
    @classmethod
    def _define_singledispatchmethod(cls, default, **kwargs):
        if isinstance(default.func, classmethod):
            raise NotImplementedError("Operations as classmethod are not yet supported")

        @functools.wraps(default.func)
        def _wrapper(obj, /, *args, **kwargs):
            return default.__get__(obj)(*args, **kwargs)

        op = cls.define(_wrapper, **kwargs)
        op.register = default.register
        op.__isabstractmethod__ = default.__isabstractmethod__
        return op

    @define.register(_CustomSingleDispatchCallable)
    @classmethod
    def _defop_customsingledispatchcallable(
        cls, default: _CustomSingleDispatchCallable, **kwargs
    ):
        @functools.wraps(default)
        def func(*args, **kwargs):
            return default(*args, **kwargs)

        op = cls.define(func, **kwargs)
        op.dispatch = default._registry.dispatch  # type: ignore[attr-defined]
        op.register = default._registry.register  # type: ignore[attr-defined]
        return op

    @typing.final
    def __default_rule__(self, /, *args: Q.args, **kwargs: Q.kwargs) -> "Expr[V]":
        """The default rule is used when the operation is not handled.

        If no default rule is supplied, the free rule is used instead.
        """
        try:
            return self.__default__(*args, **kwargs)
        except NotHandled:
            from effectful.ops.syntax import defdata

            return typing.cast(
                Callable[Concatenate[Operation[Q, V], Q], Expr[V]], defdata
            )(self, *args, **kwargs)

    @typing.final
    def __type_rule__(self, /, *args: Q.args, **kwargs: Q.kwargs) -> type[V]:
        """Returns the type of the operation applied to arguments.

        .. note::

           The arguments are expected to be either
           :class:`effectful.internals.unification.Box`ed types or collections
           containing values and :class:`effectful.internals.unification.Box`ed
           types. Callers are expected to apply the appropriate boxing. Boxing
           the input types prevents confusion between types and values and
           allows for terms that compute on type-valued arguments.

        """
        from effectful.internals.unification import (
            freetypevars,
            nested_type,
            substitute,
            unify,
        )

        return_anno = self.__signature__.return_annotation
        if typing.get_origin(return_anno) is typing.Annotated:
            return_anno = typing.get_args(return_anno)[0]

        if return_anno is inspect.Parameter.empty:
            return typing.cast(type[V], object)
        elif return_anno is None:
            return type(None)  # type: ignore
        elif not freetypevars(return_anno):
            return return_anno

        type_args = tuple(nested_type(a).value for a in args)
        type_kwargs = {k: nested_type(v).value for k, v in kwargs.items()}
        bound_sig = self.__signature__.bind(*type_args, **type_kwargs)
        subst_type = substitute(return_anno, unify(self.__signature__, bound_sig))
        return typing.cast(type[V], subst_type)

    @functools.cached_property
    def _signature_with_scopes(self):
        from effectful.ops.syntax import Scoped

        return Scoped.infer_annotations(self.__signature__)

    @typing.final
    def __fvs_rule__(
        self, /, *args: Q.args, **kwargs: Q.kwargs
    ) -> inspect.BoundArguments:
        """Returns the sets of variables that appear free in each argument and
        keyword argument but not in the result of the operation, i.e. the
        variables bound by the operation.

        These are used by :func:`fvsof` to determine the free variables of a
        term by subtracting the results of this method from the free variables
        of the subterms, allowing :func:`fvsof` to be implemented in terms of
        :func:`evaluate` .

        """
        from effectful.ops.syntax import Scoped

        sig = self._signature_with_scopes
        bound_sig = sig.bind(*args, **kwargs)
        bound_sig.apply_defaults()

        result_sig = sig.bind(
            *(frozenset() for _ in bound_sig.args),
            **{k: frozenset() for k in bound_sig.kwargs},
        )
        for name, param in sig.parameters.items():
            if typing.get_origin(param.annotation) is typing.Annotated:
                for anno in typing.get_args(param.annotation)[1:]:
                    if isinstance(anno, Scoped):
                        param_bound_vars = anno.analyze(bound_sig)
                        if param.kind is inspect.Parameter.VAR_POSITIONAL:
                            result_sig.arguments[name] = tuple(
                                param_bound_vars for _ in bound_sig.arguments[name]
                            )
                        elif param.kind is inspect.Parameter.VAR_KEYWORD:
                            for k in bound_sig.arguments[name]:
                                result_sig.arguments[name][k] = param_bound_vars
                        else:
                            result_sig.arguments[name] = param_bound_vars

        return result_sig

    @typing.final
    def __uses_rule__(self) -> "frozenset[Operation]":
        """Returns the effect row this operation contributes *itself*: its declared
        ``Uses[...]`` if the return type is annotated, else ``{self}`` (the operation
        performs itself).

        The ``ε`` sibling of :meth:`__type_rule__` — where ``__type_rule__`` reads the
        result *type* off the return annotation, ``__uses_rule__`` reads the declared
        effect *row* off the same annotation's :class:`~effectful.ops.syntax.Uses`
        metadata. Used by :func:`effectful.ops.semantics.usesof` to accumulate a term's
        row over :func:`evaluate`, exactly as ``__fvs_rule__`` is used by :func:`fvsof`.

        Like the other rule methods this is ``@final`` and annotation-driven: a subclass
        such as ``Tool`` declares its row by annotating its return type ``Uses[...]``, not
        by overriding this method. The row is arg-independent (a composite op declares the
        ops it performs, not which it performs per call); the arg-dependent part — folding
        the effects of ``Computation`` callback arguments — is handled by ``usesof``.
        """
        from effectful.ops.syntax import Uses

        declared = Uses.declared(self.__signature__)
        return declared if declared is not None else frozenset({self})

    def __repr__(self):
        return f"{self.__class__.__name__}({self.__name__}, {self.__signature__})"

    def __str__(self):
        return self.__name__

    def __set_name__[T](self, owner: type[T], name: str) -> None:
        if not issubclass(owner, Term):
            assert not hasattr(self, "_name_on_instance"), "should only be called once"
            self._name_on_instance: str = (
                f"{INSTANCE_OP_PREFIX}_{owner.__name__}_{name}"
            )

    @overload
    def __get__[T, **P](
        self: "Operation[Concatenate[T, P], V]",
        instance: T,
        owner: type[T] | None = None,
    ) -> "Operation[P, V]": ...

    @overload
    def __get__[T, **P](
        self: "Operation[Concatenate[T, P], V]",
        instance: None,
        owner: type[T],
    ) -> "Operation[Concatenate[T, P], V]": ...

    @overload
    def __get__[T, **P](
        self: "Operation[Concatenate[type[T], P], V]",
        instance: T | None,
        owner: type[T],
    ) -> "Operation[P, V]": ...

    @overload
    def __get__[T](
        self, instance: T | None, owner: type[T] | None = None
    ) -> typing.Self: ...

    def __get__[T](
        self, instance: T | None, owner: type[T] | None = None
    ) -> "Operation[..., V] | typing.Self":
        if hasattr(instance, "__dict__") and hasattr(self, "_name_on_instance"):
            from effectful.ops.semantics import fvsof

            if self._name_on_instance in instance.__dict__:
                return instance.__dict__[self._name_on_instance]
            elif isinstance(instance, Term) or fvsof(instance):
                return types.MethodType(self, instance)  # type: ignore[return-value]
            else:

                @functools.wraps(self)
                def _instance_op(instance, /, *args, **kwargs):
                    from effectful.ops.syntax import defdata

                    default_result = self(instance, *args, **kwargs)
                    if (
                        isinstance(default_result, Term)
                        and default_result.op is self
                        and isinstance(self.__get__(default_result.args[0]), Operation)
                    ):
                        # Given a term cls_op(instance, *args, **kwargs),
                        #   such that instance_op = cls_op.__get__(instance),
                        #   rewrite to a new term instance_op(*args, **kwargs)
                        #   so that the instance-specific operation reappears
                        #   in the final term and is therefore visible to evaluate()
                        return defdata(
                            self.__get__(default_result.args[0]),
                            *default_result.args[1:],
                            **default_result.kwargs,
                        )
                    else:
                        return default_result

                instance_op = self.define(types.MethodType(_instance_op, instance))
                instance.__dict__[self._name_on_instance] = instance_op
                return instance_op
        elif instance is not None:
            return types.MethodType(self, instance)  # type: ignore[return-value]
        else:
            return self

    @functools.cached_property
    def _next_rule_with_args(self):
        from effectful.internals.runtime import _restore_args

        rule = (
            self.__default_rule__
            if isinstance(self, ApplyOperation)
            else functools.partial(self.__apply__, self)
        )
        return _restore_args(rule)

    # Explicit self avoids ty inferring an implicit Self bound that rejects
    # polymorphic calls through subclasses such as Tool.
    def __call__(self: "Operation[Q, V]", /, *args: Q.args, **kwargs: Q.kwargs) -> V:
        from effectful.internals.runtime import get_interpretation
        from effectful.ops.semantics import fwd, handler

        intp = get_interpretation()

        self_handler = intp.get(self)
        if self_handler is not None:
            # Operation handlers forward through apply before reaching the default.
            # Apply handlers forward to their own generated/default implementation.
            fwd_intp = typing.cast(Interpretation, {fwd: self._next_rule_with_args})
            with handler(fwd_intp):
                return self_handler(*args, **kwargs)
        elif isinstance(self, ApplyOperation):
            return self.__default__(*args, **kwargs)
        else:
            return self.__apply__(self, *args, **kwargs)

    def __init_subclass__(cls, *, _generate_apply: bool = True, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if not _generate_apply:
            return

        assert "__apply__" not in cls.__dict__, "Cannot manually override apply"
        assert isinstance(cls.__apply__, ApplyOperation)

        cls.__apply__ = cls.__apply__.define(  # type: ignore[assignment]
            staticmethod(
                functools.wraps(cls.__apply__)(  # type: ignore[arg-type]
                    functools.partial(
                        lambda app, op, /, *args, **kwargs: app(op, *args, **kwargs),
                        cls.__apply__,
                    )
                )
            )
        )


class ApplyOperation[**Q, V](Operation[Q, V], _generate_apply=False):
    """An operation that implements application for an Operation subclass."""


if typing.TYPE_CHECKING:

    class _ApplyOperation(ApplyOperation[..., Any]):
        """The type of Operation.__apply__, generic in the applied operation."""

        def __call__[**A, B](
            self, op: "Operation[A, B]", /, *args: A.args, **kwargs: A.kwargs
        ) -> B: ...

        def __get__(
            self, instance: Any, owner: "type | None" = None
        ) -> "typing.Self": ...

else:
    _ApplyOperation = ApplyOperation


def __apply__[**A, B](op: Operation[A, B], /, *args: A.args, **kwargs: A.kwargs) -> B:
    """Apply ``op`` to ``args``, ``kwargs`` in interpretation ``intp``.

    Handling :func:`Operation.__apply__` changes the evaluation strategy of terms.

    **Example usage**:

    >>> @Operation.define
    ... def add(x: int, y: int) -> int:
    ...     return x + y
    >>> @Operation.define
    ... def mul(x: int, y: int) -> int:
    ...     return x * y

    ``add`` and ``mul`` have default rules, so this term evaluates:

    >>> mul(add(1, 2), 3)
    9

    By installing an :func:`Operation.__apply__` handler, we capture the term instead:

    >>> from effectful.ops.syntax import defdata
    >>> from effectful.ops.semantics import handler
    >>> with handler({Operation.__apply__: defdata}):
    ...     term = mul(add(1, 2), 3)
    >>> print(str(term))
    mul(add(1, 2), 3)

    """
    return op.__default_rule__(*args, **kwargs)  # type: ignore[return-value]


Operation.__apply__ = ApplyOperation.define(staticmethod(__apply__))  # type: ignore[arg-type, assignment]
del __apply__


class Term[T](abc.ABC):
    """A term in an effectful computation is a is a tree of :class:`Operation`
    applied to values.

    """

    __match_args__ = ("op", "args", "kwargs")

    @property
    @abc.abstractmethod
    def op(self) -> Operation[..., T]:
        """Abstract property for the operation."""
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def args(self) -> Sequence["Expr[Any]"]:
        """Abstract property for the arguments."""
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def kwargs(self) -> Mapping[str, "Expr[Any]"]:
        """Abstract property for the keyword arguments."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.op!r}, {self.args!r}, {self.kwargs!r})"

    def __str__(self) -> str:
        from effectful.internals.runtime import interpreter
        from effectful.ops.semantics import apply, as_tuple, evaluate
        from effectful.ops.syntax import (
            ConstructorOperation,
            DataclassConstructorOperation,
        )

        fresh: dict[str, dict[Operation, int]] = collections.defaultdict(dict)

        def op_str(op):
            """Return a unique (in this term) name for the operation."""
            name = op.__name__
            if name not in fresh:
                fresh[name] = {op: 0}
            if op not in fresh[name]:
                fresh[name][op] = len(fresh[name])

            n = fresh[name][op]
            if n == 0:
                return name
            return f"{name}!{n}"

        class _Rendered(str):
            def __repr__(self):
                return self

        def term_str(term):
            return op_str(term) if isinstance(term, Operation) else str(term)

        def _format_call(name, args, kwargs) -> str:
            args_str = ", ".join(map(term_str, args)) if args else ""
            kwargs_str = (
                ", ".join(f"{k}={term_str(v)}" for k, v in kwargs.items())
                if kwargs
                else ""
            )

            ret = f"{name}({args_str}"
            if kwargs:
                ret += f"{', ' if args else ''}"
            return _Rendered(f"{ret}{kwargs_str})")

        def _apply(op, /, *args, **kwargs) -> str:
            return _format_call(op_str(op), args, kwargs)

        def _constructor_apply(op, /, *args, **kwargs):
            # Dataclass constructors are introduced by evaluate() while traversing
            # an operation's arguments. They are traversal machinery, not nodes in
            # the expression being displayed.
            constructor = op.__signature__.return_annotation
            name = getattr(constructor, "__name__", str(constructor))
            return _format_call(name, args, kwargs)

        def _construct_collection(constructor, items):
            return constructor(
                _Rendered(op_str(item)) if isinstance(item, Operation) else item
                for item in items
            )

        collection_constructors = {
            ConstructorOperation.define(constructor): functools.partial(
                _construct_collection, constructor
            )
            for constructor in (tuple, list, dict, set, frozenset)
        }
        with interpreter(
            {
                apply: _apply,
                ConstructorOperation.__apply__: _constructor_apply,
                DataclassConstructorOperation.__apply__: _constructor_apply,
                as_tuple: lambda *args: args,
                **collection_constructors,
            }
        ):
            return str(typing.cast(str, evaluate(self)))


try:
    from prettyprinter import install_extras, pretty_call, register_pretty
    from prettyprinter.doc import LINE, concat, group, nest
    from prettyprinter.prettyprinter import general_identifier, pretty_python_value

    install_extras({"dataclasses"})

    def _pretty_operation_name(value: Operation, ctx, expr=None):
        """Give an operation a short name that is unique within the output."""
        default_name = str(value)
        fresh_by_name = ctx.get("fresh_by_name")
        if fresh_by_name is None:
            fresh_by_name = {}
            ctx = ctx.assoc("fresh_by_name", fresh_by_name)

            # Seed the shared name table from the entire expression.  Besides
            # terms, fvsof traverses mappings, sequences, and dataclasses via
            # collection constructor operations, so raw Operation values get
            # the same name when prettyprinter reaches them later.
            if expr is not None:
                from effectful.ops.semantics import fvsof

                operations = (value, *(op for op in fvsof(expr) if op is not value))
                for op in operations:
                    same_name = fresh_by_name.setdefault(str(op), {})
                    same_name.setdefault(op, len(same_name))

        fresh = fresh_by_name.setdefault(default_name, {})
        fresh_ctr = fresh.setdefault(value, len(fresh))
        name = default_name + (f"!{fresh_ctr}" if fresh_ctr > 0 else "")
        return name, ctx

    @register_pretty(Operation)
    def pretty_operation(value: Operation, ctx):
        """Pretty print raw operations, including those nested in collections."""
        name, _ = _pretty_operation_name(value, ctx)
        return general_identifier(name)

    # Larger values bind more tightly. Associativity indicates which nested
    # operand may omit parentheses when it has the same precedence.
    _BINARY_DUNDER_OPERATORS = {
        "__or__": ("|", 40, "left"),
        "__xor__": ("^", 50, "left"),
        "__and__": ("&", 60, "left"),
        "__lshift__": ("<<", 70, "left"),
        "__rshift__": (">>", 70, "left"),
        "__add__": ("+", 80, "left"),
        "__sub__": ("-", 80, "left"),
        "__mul__": ("*", 90, "left"),
        "__matmul__": ("@", 90, "left"),
        "__truediv__": ("/", 90, "left"),
        "__floordiv__": ("//", 90, "left"),
        "__mod__": ("%", 90, "left"),
        "__pow__": ("**", 110, "right"),
        "__eq__": ("==", 30, "none"),
        "__ne__": ("!=", 30, "none"),
        "__lt__": ("<", 30, "none"),
        "__le__": ("<=", 30, "none"),
        "__gt__": (">", 30, "none"),
        "__ge__": (">=", 30, "none"),
    }
    _UNARY_DUNDER_OPERATORS = {
        "__pos__": ("+", 100),
        "__neg__": ("-", 100),
        "__invert__": ("~", 100),
    }

    def _parenthesize(doc):
        return concat(["(", doc, ")"])

    def _pretty_dunder_operand(value, ctx, precedence, associativity, side):
        doc = pretty_python_value(value, ctx)
        if not isinstance(value, Term):
            return doc

        child_name = value.op.__name__
        if child_name in _BINARY_DUNDER_OPERATORS:
            child_precedence = _BINARY_DUNDER_OPERATORS[child_name][1]
        elif child_name in _UNARY_DUNDER_OPERATORS:
            child_precedence = _UNARY_DUNDER_OPERATORS[child_name][1]
        else:
            return doc

        needs_parens = child_precedence < precedence or (
            child_precedence == precedence
            and (associativity == "none" or associativity != side)
        )
        return _parenthesize(doc) if needs_parens else doc

    def _pretty_dunder(value: Term, ctx):
        name = value.op.__name__
        if (
            not value.kwargs
            and len(value.args) == 1
            and name in _UNARY_DUNDER_OPERATORS
        ):
            symbol, precedence = _UNARY_DUNDER_OPERATORS[name]
            operand = _pretty_dunder_operand(
                value.args[0], ctx, precedence, "right", "right"
            )
            return concat([symbol, operand])

        if (
            not value.kwargs
            and len(value.args) == 2
            and name in _BINARY_DUNDER_OPERATORS
        ):
            symbol, precedence, associativity = _BINARY_DUNDER_OPERATORS[name]
            left = _pretty_dunder_operand(
                value.args[0], ctx, precedence, associativity, "left"
            )
            right = _pretty_dunder_operand(
                value.args[1], ctx, precedence, associativity, "right"
            )
            return group(concat([left, f" {symbol}", nest(4, concat([LINE, right]))]))

        return None

    @register_pretty(Term)
    def pretty_term(value: Term, ctx):
        op_name, ctx = _pretty_operation_name(value.op, ctx, value)
        dunder_doc = _pretty_dunder(value, ctx)
        if dunder_doc is not None:
            return dunder_doc
        return pretty_call(ctx, op_name, *value.args, **value.kwargs)

except ImportError:
    pass


#: An expression is either a value or a term.
type Expr[T] = T | Term[T]


class _InterpretationMeta(_ProtocolMeta):
    def __instancecheck__(cls, instance):
        return isinstance(instance, collections.abc.Mapping) and all(
            isinstance(k, Operation) and callable(v) for k, v in instance.items()
        )


@runtime_checkable
class Interpretation[T, V](typing.Protocol, metaclass=_InterpretationMeta):
    """An interpretation is a mapping from operations to their implementations."""

    def keys(self):
        raise NotImplementedError

    def values(self):
        raise NotImplementedError

    def items(self):
        raise NotImplementedError

    @overload
    def get(self, key: Operation[..., T], /) -> Callable[..., V] | None:
        raise NotImplementedError

    @overload
    def get(
        self, key: Operation[..., T], default: Callable[..., V], /
    ) -> Callable[..., V]:
        raise NotImplementedError

    @overload
    def get[S](self, key: Operation[..., T], default: S, /) -> Callable[..., V] | S:
        raise NotImplementedError

    def __getitem__(self, key: Operation[..., T]) -> Callable[..., V]:
        raise NotImplementedError

    def __contains__(self, key: Operation[..., T]) -> bool:
        raise NotImplementedError

    def __iter__(self):
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class Annotation(abc.ABC):
    @classmethod
    @abc.abstractmethod
    def infer_annotations(cls, sig: inspect.Signature) -> inspect.Signature:
        raise NotImplementedError
