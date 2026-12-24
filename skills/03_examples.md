# Nostos End-to-End Examples

Complete, runnable programs using the real stdlib APIs.

## Read JSON File and Extract Data

```nostos
use stdlib.json.{jsonParse}

type User = { id: Int, name: String, email: String }
type UsersFile = { users: List[User] }

main() = {
    # File.readAll throws on error; catch to handle it
    content = try { File.readAll("users.json") } catch { e -> {
        println("Failed to read file: " ++ show(e))
        "{\"users\": []}"
    }}

    # Parse JSON into a typed structure with fromJson + annotation
    data: UsersFile = fromJson(jsonParse(content))

    activeUsers = data.users.filter(u => u.email.contains("@"))

    println("Found " ++ show(activeUsers.length()) ++ " users:")
    activeUsers.each(u => println("  - " ++ u.name ++ " <" ++ u.email ++ ">"))
}
```

**Sample users.json:**
```json
{
  "users": [
    {"id": 1, "name": "Alice", "email": "alice@example.com"},
    {"id": 2, "name": "Bob", "email": "bob@example.com"}
  ]
}
```

## HTTP Request and Parse Response

```nostos
use stdlib.json.{jsonParse}

type Post = { id: Int, title: String, body: String, userId: Int }

# Http.get throws on network errors and returns a response
# with .status and .body
fetchPost(id: Int) -> Result[Post, String] = {
    try {
        resp = Http.get("https://jsonplaceholder.typicode.com/posts/" ++ show(id))
        if resp.status == 200 then {
            p: Post = fromJson(jsonParse(resp.body))
            Ok(p)
        } else {
            Err("HTTP " ++ show(resp.status))
        }
    } catch { e -> Err(show(e)) }
}

main() = {
    match fetchPost(1) {
        Ok(post) -> println("Title: " ++ post.title)
        Err(e) -> println("Failed: " ++ e)
    }
}
```

## POST Request with JSON Body

```nostos
use stdlib.json.{jsonParse, toJson}

type CreateUser = { name: String, email: String }
type UserResponse = { id: Int, name: String, email: String }

createUser(user: CreateUser) -> Result[UserResponse, String] = {
    headers = [("Content-Type", "application/json"),
               ("Authorization", "Bearer " ++ apiKey())]
    try {
        resp = Http.request("POST", "https://api.example.com/users",
                            headers, toJson(user))
        if resp.status >= 200 && resp.status < 300 then {
            created: UserResponse = fromJson(jsonParse(resp.body))
            Ok(created)
        } else {
            Err("HTTP " ++ show(resp.status) ++ ": " ++ resp.body)
        }
    } catch { e -> Err(show(e)) }
}

apiKey() = match Env.get("API_KEY") {
    Some(k) -> k
    None -> "default-key"
}

main() = {
    newUser = CreateUser(name: "Alice", email: "alice@example.com")
    match createUser(newUser) {
        Ok(created) -> println("Created user with ID: " ++ show(created.id))
        Err(e) -> println("Failed: " ++ e)
    }
}
```

## Simple CLI Tool

```nostos
# Word count tool: count lines, words, chars in files

countFile(path: String) -> Result[(Int, Int, Int), String] = {
    try {
        content = File.readAll(path)
        lines = content.split("\n").length()
        words = content.split("\n").flatMap(l => l.split(" "))
                       .filter(s => s.length() > 0).length()
        chars = content.length()
        Ok((lines, words, chars))
    } catch { e -> Err(show(e)) }
}

main() = {
    args = Env.args()
    if args.length() < 3 then {
        println("Usage: wc <file1> [file2] ...")
    } else {
        files = args.drop(2)  # The interpreter and the script come first
        files.each(path => {
            match countFile(path) {
                Ok((lines, words, chars)) ->
                    println(show(lines) ++ "\t" ++ show(words) ++ "\t" ++
                            show(chars) ++ "\t" ++ path)
                Err(e) -> println("Error reading " ++ path ++ ": " ++ e)
            }
        })
    }
}
```

## Simple HTTP Server

```nostos
use stdlib.server.*
use stdlib.json.{jsonParse, toJson}

type Todo = { id: Int, title: String, done: Bool }
type NewTodo = { title: String }

mvar todos: List[Todo] = [
    Todo(1, "Learn Nostos", false),
    Todo(2, "Build something", false)
]

mvar nextId: Int = 3

handler(req) = match (req.method, req.path) {
    ("GET", "/todos") -> respondJson(req, toJson(todos))
    ("POST", "/todos") -> {
        data: NewTodo = fromJson(jsonParse(req.body))
        todo = Todo(nextId, data.title, false)
        nextId = nextId + 1
        todos = todos ++ [todo]
        respondJson(req, toJson(todo))
    }
    _ -> respond404(req)
}

main() = {
    println("Server running on http://localhost:8080")
    serve(8080, handler)   # spawns one process per request
}
```

## Data Pipeline with Error Handling

```nostos
use stdlib.json.{jsonParse}

type RawRecord = { id: String, value: String }
type ProcessedRecord = { id: Int, value: Float }

parseRecord(raw: RawRecord) -> Result[ProcessedRecord, String] =
    match (raw.id.toInt(), raw.value.toFloat()) {
        (Some(id), Some(v)) -> Ok(ProcessedRecord(id, v))
        (None, _) -> Err("Invalid id: " ++ raw.id)
        _ -> Err("Invalid value: " ++ raw.value)
    }

processContent(content: String) -> (List[ProcessedRecord], List[String]) = {
    records: List[RawRecord] = fromJson(jsonParse(content))
    results = records.map(parseRecord)
    oks = results.flatMap(r => match r { Ok(p) -> [p], _ -> [] })
    errs = results.flatMap(r => match r { Err(e) -> [e], _ -> [] })
    (oks, errs)
}

main() = {
    content = "[{\"id\": \"1\", \"value\": \"2.5\"}, {\"id\": \"x\", \"value\": \"3\"}]"
    (records, errors) = processContent(content)

    println("Processed " ++ show(records.length()) ++ " records")
    errors.each(e => println("  error: " ++ e))

    if records.length() > 0 then {
        avg = records.map(r => r.value).sum() / records.length().toFloat()
        println("Average value: " ++ show(avg))
    } else { () }
}
```

## WebSocket Client

```nostos
main() = {
    ws = WebSocket.connect("wss://echo.websocket.org")

    WebSocket.send(ws, "Hello!")

    response = WebSocket.recv(ws)   # blocks until a message arrives
    println("Received: " ++ response)

    WebSocket.close(ws)
}
```

## Concurrent Task Processing

```nostos
type Task = { id: Int, data: String }
type TaskResult = { id: Int, result: String, success: Bool }

processTask(task: Task) -> TaskResult = {
    sleep(100)   # simulate work
    if task.data.length() > 0 then {
        TaskResult(task.id, "Processed: " ++ task.data.toUpper(), true)
    } else {
        TaskResult(task.id, "Empty data", false)
    }
}

main() = {
    tasks = [Task(1, "hello"), Task(2, "world"), Task(3, ""),
             Task(4, "nostos"), Task(5, "rocks")]

    println("Processing " ++ show(tasks.length()) ++ " tasks...")

    # parMap runs the function on each element in parallel processes
    results = tasks.parMap(processTask)

    successes = results.filter(r => r.success)
    failures = results.filter(r => !r.success)

    println("Completed: " ++ show(successes.length()) ++ " succeeded, " ++
            show(failures.length()) ++ " failed")
    successes.each(r => println("  [" ++ show(r.id) ++ "] " ++ r.result))
}
```

## Configuration with Defaults

```nostos
use stdlib.json.{jsonParse}

type Config = { host: String, port: Int, debug: Bool }

defaultConfig() = Config(host: "localhost", port: 8080, debug: false)

# Load config from a file, falling back to defaults
loadConfig(path: String) -> Config =
    try {
        c: Config = fromJson(jsonParse(File.readAll(path)))
        c
    } catch { _ -> defaultConfig() }

main() = {
    config = loadConfig("config.json")
    println("Starting on " ++ config.host ++ ":" ++ show(config.port))
}
```
