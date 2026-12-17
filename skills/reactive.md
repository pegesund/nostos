# Reactive Programming in Nostos

## Reactive Records

Reactive records track changes to their fields and notify listeners.
Declare with `reactive`, construct like an ordinary record (positional or
named arguments — there is NO `Type { field: v }` construction syntax):

```nostos
reactive Counter = { value: Int, label: String }

main() = {
    c = Counter(value: 0, label: "start")   # or Counter(0, "start")
    c.value = 1        # plain assignment mutates the shared reactive cell
    c.value            # reads see the latest value
}
```

## onChange on Records

One callback covers ALL fields; it receives `(fieldName, oldValue, newValue)`
and runs synchronously, in registration order, immediately at each assignment:

```nostos
reactive Point = { x: Int, y: Int }

mvar log: List[String] = []

main() = {
    p = Point(x: 0, y: 0)
    p.onChange((fieldName, oldVal, newVal) => {
        log = log ++ [fieldName ++ ":" ++ show(oldVal) ++ "->" ++ show(newVal)]
    })
    p.x = 1
    p.y = 2
    log        # [x:0->1, y:0->2]
}
```

There is no per-field registration form (`onChange("x", ...)` does not exist).
Match on `fieldName` inside the callback instead.

### Accumulate results in an mvar, not a local var

Callbacks are stored process-independently so a reactive record can be shared
across processes. A captured local `var` is therefore a SNAPSHOT, exactly as
in `spawn`: assignments to it from inside the callback are invisible outside.
Write results to a module-level `mvar` (as above) — that is the supported
pattern. `println` and other effects work normally.

## Reactive Variants

A reactive variant is created by annotating a binding with the reactive type;
read with `.get()`, change with `.set(...)`:

```nostos
reactive Status = Loading | Ready | Failed(String)

mvar result: String = ""

main() = {
    status: Status = Loading
    status.onChange((oldVal, newVal) => {    # (old, new) - no field name
        result = show(oldVal) ++ "->" ++ show(newVal)
    })
    status.set(Ready)                        # callback fires synchronously
    match status.get() {
        Loading -> "Loading"
        Ready -> "Ready"
        Failed(msg) -> "Failed: " ++ msg
    }
}
```

## Sharing Across Processes

A reactive record captured by a spawned process is SHARED, not copied —
the child's mutation is visible in the parent:

```nostos
reactive Box = { value: Int }

main() = {
    b = Box(value: 0)
    me = self()
    spawn(() => {
        b.value = 42
        me <- "done"
    })
    receive { _ -> () }
    b.value      # 42
}
```

## Component Dependency Tracking

The render machinery (used by rweb) tracks which component reads which
reactive record:

```nostos
reactive Counter = { value: Int }

main() = {
    counter = Counter(0)

    RenderStack.push("compA")    # begin tracking reads for component compA
    _ = counter.value            # compA now depends on counter
    RenderStack.pop()

    counter.value = 1            # marks compA for re-render

    changed = Reactive.getChangedRecordIds()   # ids of modified records;
                                               # reading clears the list
    pending = Reactive.flushPending()          # component ids queued for
                                               # re-render, cleared on read
    pending
}
```

See `tests/reactive/` for working examples of every feature above, and
`stdlib/rweb.nos` for the reactive web framework built on this machinery.
