# Native results clients

The C++17 example reads the schemas, result identity and typed column views from a prepared model's results library. The local dashboard uses the same executable through a loopback Node.js server. Its report catalog comes from the installed library.

## Build on Windows

Use an x64 Visual Studio Developer PowerShell. From `compiler-v3`, set `$model` to the directory containing the prepared results DLL and `$importLibrary` to the corresponding import library.

```powershell
cl.exe /nologo /std:c++17 /EHsc /O2 /W4 /WX /MT m1/clients/results_cli.cpp `
    "/Fo$model/results_cli.obj" $importLibrary "/Fe$model/results_cli.exe"
```

## Read the results

```powershell
& "$model/results_cli.exe" describe
& "$model/results_cli.exe" run $book monthly_cf policy_expenses
& "$model/results_cli.exe" page $book 0 100 policy_expenses
```

Supply `$book` as a compatible `MXRBK1` book from model preparation. The pack writer `write_book` takes the schema digest from `emit_config` and ordered rows of `(point_id, months, tau, inputs, passthrough)`. The CLI reads the packed book in the native library. [Pack writer and schema generation](../results.py)

The example report names apply when the installed model declares them. `page` takes a zero-based offset and a maximum row count per report. Each result includes an ordered field schema and one array per field. The field schema carries the physical type, unit and key flag. JSON numbers carry `f64` values, and decimal strings carry `i64` and `u64` values. Row counts, offsets and the request mask are decimal strings too.

## Open the dashboard

With Node.js 22 or newer, start the server and open the printed `http://127.0.0.1` address.

```powershell
node m1/clients/server.mjs "$model/results_cli.exe" Baseline $book Revised $reboundBook
```

The command accepts one or more display-name and book-path pairs. Use compatible books to offer different data or scenarios. Choose a book and one or more advertised reports, then select **Run reports**. The dashboard requests up to 100 rows per selected report. **Next rows** and **Previous rows** request another slice and check that the result identity still matches. Each request opens its selected book and runs the reports in a new native worker. The server accepts up to four active workers and exposes the browser only to the configured book names and declared reports.

**Cancel** or a superseding selection aborts the fetch. The server requests worker termination when the connection closes before delivery. Its diagnostic output distinguishes a signaled exit from a completed result discarded on disconnect. The page checks the latest revision and current selection before publishing each response. Stop the server with Ctrl+C.
