# Modules in Nostos

## File Structure

```
project/
├── main.nos          # Entry point with main()
├── utils.nos         # Module file
├── models/
│   ├── user.nos      # Nested module
│   └── order.nos
└── nostos.toml       # Optional project config
```

## Importing Modules

```nostos
# Import all public names from a module (file in same directory).
# Bare `use utils` is NOT valid - always .* or a {name} list.
use utils.*

# Both qualified and bare names work after use utils.*
utils.helper()
helper()
utils.Config

# Nested module (file models/user.nos)
use models.user.*

user.createUser("Alice")
```

## Selective Imports

```nostos
# Import specific names only
use utils.{helper, Config}

helper()                # Imported names are in scope
Config

# There is no alias form (`use x as y` is not supported);
# use the qualified name instead.
```

## Public vs Private

```nostos
# In utils.nos:

# Public function (accessible from other modules)
pub helper() = "I'm public"

# Public type
pub type Config = { name: String, value: Int }

# Private function (only in this module)
internalHelper() = "I'm private"

# Private type
type InternalState = { data: List[Int] }
```

## Exporting

```nostos
# Everything marked `pub` is exported

# Public function
pub greet(name: String) = "Hello, " ++ name

# Public type
pub type User = { name: String, email: String }

# Public constant
pub const MAX_USERS = 100

# Public trait
pub trait Serializable
    serialize(self) -> String
end
```

## Module Example

```nostos
# math_utils.nos

pub const PI = 3.14159

pub square(x: Float) = x * x

pub cube(x: Float) = x * x * x

pub circleArea(radius: Float) = PI * square(radius)

# Private helper
clamp(x, min, max) = {
    if x < min then min
    else if x > max then max
    else x
}

pub clampedSquare(x: Float) = square(clamp(x, 0.0, 100.0))
```

```nostos
# main.nos

use math_utils.*

main() = {
    println("PI = " ++ show(PI))
    println("5^2 = " ++ show(square(5.0)))
    println("Circle area = " ++ show(circleArea(3.0)))
}
```

## Standard Library Imports

```nostos
# Core stdlib modules are auto-imported; non-core ones need a use
use stdlib.json.{jsonParse}
use stdlib.url.*

# Using stdlib
jsonParse("{\"key\": \"value\"}")
```

## Circular Dependencies

```nostos
# Nostos handles circular imports
# But prefer avoiding them for clarity

# a.nos
use b.*
pub aFunc() = bFunc() + 1

# b.nos
use a.*
pub bFunc() = 10
# Avoid calling a.aFunc() here - would cause infinite loop
```

## Project Configuration (nostos.toml)

```toml
[project]
name = "myproject"
version = "0.1.0"

[dependencies]
# External packages (from GitHub)
nalgebra = { git = "https://github.com/user/nalgebra-nos" }

[extensions]
# Native extensions
glam = { version = "0.1.0" }
```

## Visibility Rules

```nostos
# Public items are accessible from anywhere
pub type PublicType = { data: Int }
pub publicFunc() = 42

# Private items only in same module
type PrivateType = { secret: String }
privateFunc() = "hidden"

# Trait implementations follow the type's visibility
PublicType: Show
    show(self) = show(self.data)
end
```

## Nested Modules

```nostos
# models/user.nos
pub type User = { id: Int, name: String }

pub createUser(name: String) -> User = User(0, name)

pub validateEmail(email: String) -> Bool =
    email.contains("@")
```

```nostos
# main.nos
use models.user.{User, createUser}

main() = {
    user = createUser("Alice")
    println(user.name)
}
```

## No Re-exporting

There is no `pub use`: a module's imports are not visible through it.
Import each module directly where you need it.

## Module-Level State

Statements do not run at module level (there is no "runs on import" code).
Module-level bindings are `pub const` for constants and `mvar` for mutable
state:

```nostos
# config.nos
pub const DEBUG = true

mvar connectionCount: Int = 0    # Module-level mutable state
```

## Best Practices

```nostos
# 1. One module = one responsibility
# Good: user.nos for user-related code
# Bad: utils.nos with everything

# 2. Explicit exports: mark the public API with pub
pub type User = { id: Int, name: String }

# 3. Qualified names work after use mod.* and make origins clear
use models.user.*
models.user.createUser("Alice")

# 4. Selective imports keep the namespace clean
use models.order.{Order}
use models.product.{Product}
```
