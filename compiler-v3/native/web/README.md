# Optional local browser demo

Run from the parent `native` directory with Node.js 22+ and the native build tools.
Choose an unused output directory. There are no npm dependencies.

```bash
bash check.sh out
node web/check.mjs out/dashboard
node web/server.mjs out/dashboard
```

Open [the local dashboard](http://127.0.0.1:8080) and move the monthly growth slider.
Stop the server with Ctrl+C. The baseline at −1% gives 136.61. Growth of +1% gives
310.69, a difference of 174.08. Both totals come from the native model.

The loopback HTTP bridge keeps one single-worker C host alive. That host uses
`libmxprobe.so.1`. The bridge accepts up to 32 pending jobs, assigns distinct host
IDs across tabs and echoes each tab's own revision. The UI coalesces changes for
50 ms and discards stale replies. Dropping a reply does not cancel native work.

The smoke test starts an ephemeral loopback server, checks native values, concurrent
updates and bad requests, and exercises the page script with simulated DOM elements.
It kills its own worker to check error handling. Real browser rendering, transport
latency and multiuser deployment need separate qualification. Keep this adapter
outside the compiler and measure its size and overhead separately.
