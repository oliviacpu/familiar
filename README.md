# familiar

A small program that reports a computer's load and health to [Home Assistant](https://www.home-assistant.io). It runs on macOS, Windows and Linux, as a menu bar or tray icon, or headless in a container.

Each computer becomes a device in Home Assistant with its own sensors, one of two ways: through an MQTT broker, which Home Assistant finds by [MQTT discovery](#mqtt), or the way the phone app registers (the built-in `mobile_app` integration). No custom integration is needed.

## What Home Assistant gets

Each computer gets the sensors it can measure:

| Sensor | |
|---|---|
| `CPU`, `Memory`, `GPU` | % in use |
| `CPU temperature`, `GPU temperature` | °C |
| `Memory used` | GiB in use, the same measure as `Memory`. Attribute: `total_gib` |
| `Memory pressure` | macOS: 100 minus the kernel's free-memory percentage (`kern.memorystatus_level`, what `memory_pressure` prints as free), as macmon reports it. Attribute: `level`, the kernel's own verdict (`normal`, `warn` or `critical`, from `kern.memorystatus_vm_pressure_level`); the % can be high while it's `normal` |
| `Swap used` | macOS: GiB |
| `GPU memory used`, `GPU power` | NVIDIA: MiB in use (attribute `total_mib`) and W, from nvidia-smi, added up over the GPUs |
| `Disk` | % used on the main drive |
| `Disk <name>` | % used on each other drive built into the machine: `Disk D:` on Windows, the volume's name on a Mac, the mount folder on Linux. Attributes: `path`, `size_gb`, `free_gb` |

On Windows and macOS each `Disk` sensor also carries the health of the physical drive it's on: `drive` (`Disk 3`, `disk0`), `problem` (true when that drive reports trouble) and `health` (what it says), so a failing drive shows on every volume it holds.
| `Drive problem` | on when any drive reports trouble (see below) |
| `Network down`, `Network up` | Mbit/s |
| `Last boot`, `Battery`, `Charging` | |
| `Activity` | `Busy` or `Idle` |

**Drives** are found on every reading, so one that's added appears within a reading and one that's removed shows as unknown. Plugged-in drives (USB, SD cards, external Mac drives), network shares, CDs and DVDs, read-only volumes such as opened disk images, macOS system volumes and Linux `/boot` are left out. `disks` in the settings file (or `FAMILIAR_DISKS`, comma-separated) lists drives instead of finding them; listed paths must be mount points.

**Drive health** is each built-in drive's own report, read every 10 minutes the way smartctl and CrystalDiskInfo read it:

- **NVMe** (Windows and macOS): the SMART / health log. A problem is any critical warning (spare space low, too hot, reliability degraded, read-only), any media errors, or 90% or more of the drive's rated life used.
- **SATA** (Windows): SMART attributes and thresholds. A problem is a pre-fail attribute at its threshold, any reallocated, pending or uncorrectable sectors, or 90% wear. Wear is read only where the attribute is known to mean wear for that maker (Samsung, Intel, Crucial/Micron).
- **Other Mac drives:** macOS's SMART verdict.
- **Linux:** not yet; use smartctl on the host.

`Drive problem` has the attributes `status` (`Healthy`, or e.g. `Disk 2: 1 pending sector`) and `disks`: per drive the device (`Disk N` as in Disk Management, or `diskN`), model, bus, status, temperature, wear (% of rated life used) and power-on hours. Windows needs administrator rights for this; the scheduled task that `familiar install` creates has them.

**GPU processes.** With NVIDIA, `GPU` has the attribute `processes`: what's using the GPU, `[{"name": "ollama", "memory_mib": 5120}]`, the most memory first, at most 12. A name is the executable's file name, never its path (a path can name a user). A process counts only when nvidia-smi can both name it and say its memory. In a container it often can't name the host's processes. On Windows with a GeForce card (WDDM) it gives no process its memory and lists every program with a window, so there's no list there. When none count, the attribute is left out, since that's not knowing rather than none. A Mac's GPU power isn't read: it needs a private framework (IOReport).

**Activity** is `Busy` when the median CPU or GPU load over the last four readings (two minutes) is at or above a threshold: 25% CPU or 20% GPU by default. Memory isn't counted, because apps keep memory while idle. A `history_stats` helper in Home Assistant can turn it into hours busy per day.

A computer running local model servers (Ollama, llama.cpp, LocalAI's fronts and router) also gets their sensors, and on a Mac the agent harnesses' conversations: see [AI engines](#ai-engines).

Readings stop while a computer sleeps. Over MQTT its sensors go unavailable about 45 seconds later (its Last Will, below). With mobile_app Home Assistant keeps the last value, so a template helper that checks how recent the last report is (`last_reported`) is useful for an on/off status.

## Install

Download the build for the computer from the [latest release](https://github.com/oliviacpu/familiar/releases/latest):

- **macOS** (Apple silicon and Intel): `familiar-macos`. Put it somewhere it can stay, e.g. `mkdir -p ~/Applications && mv ~/Downloads/familiar-macos ~/Applications/familiar && chmod +x ~/Applications/familiar`. If a browser downloaded it, also run `xattr -d com.apple.quarantine ~/Applications/familiar`.
- **Windows:** `familiar-windows.exe`, e.g. as `%LocalAppData%\Programs\familiar\familiar.exe`.
- **Linux:** `familiar-linux-amd64` or `familiar-linux-arm64`, e.g. as `~/.local/bin/familiar`.

Connect it to Home Assistant through the MQTT broker (see [MQTT](#mqtt)), with the broker user's password on standard input:

```
op read "op://<vault>/<item>/password" | familiar setup --mqtt-url tcp://homeassistant.local:1883 --name <computer name> --mqtt-password-stdin
```

Or with mobile_app, using a long-lived access token (Profile → Security), which is used once to register and isn't saved:

```
familiar setup --url http://homeassistant.local:8123 --token <token> --name <computer name>
```

Then start it at sign-in, and now:

```
familiar install
```

- **macOS:** a LaunchAgent (`~/Library/LaunchAgents/zone.olivia.familiar.plist`), logging to `~/Library/Logs/familiar.log`, with an icon in the menu bar.
- **Windows:** one administrator prompt, then it installs [PawnIO](https://pawnio.eu) if it's missing (for the CPU temperature) and creates the scheduled task **Familiar**, which starts it at sign-in with administrator rights and no prompt. It logs to `%LocalAppData%\familiar\familiar.log`. Icon in the notification area.
- **Linux desktop:** a systemd user service (`~/.config/systemd/user/familiar.service`) that starts and stops with the desktop session and restarts familiar if it crashes, logging to the journal (`journalctl --user -u familiar`). The icon goes in the panel (StatusNotifierItem; GNOME needs the AppIndicator extension).

`familiar uninstall` removes the login item, task or service again. `familiar once` prints a reading without sending it, `familiar drives` prints each drive's health, and `familiar temps` lists the temperature sensors it found.

Settings are in `config.json` in the user's config folder (`~/Library/Application Support/familiar`, `%AppData%\familiar`, `~/.config/familiar`). Every setting can also come from a `FAMILIAR_*` variable; see `config.go`.

## The menu

The icon's menu is titled with the computer's name and when it last reported, with any sending problem under it. The readings that have somewhere to look closer open it when clicked: CPU and activity open Activity Monitor (on its CPU tab), Task Manager or the system monitor; memory, storage, GPU, network and battery open their own tab or settings page. The rest are labels.

## Reporting before sign-in, with the menu after

A login item only runs once someone signs in. To report from boot, run `familiar run` as a boot task instead: on Windows a scheduled task with a boot trigger that runs as the user without storing a password (logon type S4U, highest privileges for drive health), with `FAMILIAR_CONFIG` pointing at the settings file. Windows runs it in session 0, which has no taskbar, so it can't show its icon.

`familiar tray` puts the icon back. It only shows the menu: it follows what the reporting copy sends over MQTT (the retained state and availability), with its own client ID and its own log (`familiar-tray.log`), and sends nothing, so the two never collide. It also says when the reporter stops: "Not reporting" once its availability goes offline, or "No reading since…" after three intervals without one. Start it at sign-in (a login item or a scheduled task with a logon trigger) as a separate copy, `familiar-tray.exe`, so `familiar install` and updates, which stop other `familiar.exe` processes, leave it alone. It needs MQTT; it doesn't update itself.

## Updates

Installed copies update themselves. A few minutes after starting, and every 6 hours after that, familiar checks the latest release here. If there's a newer version it downloads the build for its platform and installs it only if:
1. the release's `SHA256SUMS` carries a valid signature from the release key built into familiar, and
2. the download matches its checksum in that file.

Then it restarts into the new version. Set `"auto_update": false` (or `FAMILIAR_AUTO_UPDATE=false`) to turn this off. The container image never updates itself; pull a new tag instead.

## MQTT

familiar reports through an MQTT broker (Mosquitto, say) whenever `mqtt_url` is set, and through the webhook otherwise. Home Assistant's [MQTT integration](https://www.home-assistant.io/integrations/mqtt/) finds the computer and its sensors by discovery.

`familiar setup --mqtt-url tcp://<broker>:1883 --name <name> --mqtt-password-stdin` saves the broker, the user, the password and this computer's IDs, then sends a reading to check them. It changes only what it's given: the other settings (`auto_update`, `disks`, thresholds) stay, the webhook's too, so removing `mqtt_url` goes back to it, and `--name` can be left out when one is saved. The password comes from standard input, or `FAMILIAR_MQTT_PASSWORD` (handy on Windows), never from a flag. It's kept in the settings file, which only the user can read, the way the webhook ID is. `--mqtt-user` and `--entity-prefix` are optional.

- **`device_id`** names the computer in its topics: a slug of the name (`Office PC` is `office_pc`) unless set. Setup saves it, so renaming the computer later doesn't move it.
- **`mqtt_user`** is the device ID unless set. Keep them the same where the broker's ACL gives each user only its own topics; familiar warns when they differ:
  ```
  pattern readwrite familiar/%u/#
  pattern readwrite homeassistant/+/%u/#
  pattern read homeassistant/status
  ```
- **`entity_prefix`** starts every entity ID; see below.

Its topics, all retained:

| Topic | |
|---|---|
| `familiar/<device_id>/availability` | `online` while it's connected. `offline` when it quits, and as its Last Will, which the broker sends when it loses the computer (about 45 s after it sleeps or crashes). |
| `familiar/<device_id>/state` | One JSON object per reading: each sensor's state under its ID (`cpu`, `disk_d`, `drive_problem`…; binary sensors are `ON` or `OFF`, and one that has gone away is `null`, so unknown), and its attributes under `attrs.<id>`. |
| `homeassistant/device/<device_id>/config` | [Device discovery](https://www.home-assistant.io/integrations/mqtt/#device-discovery-payload): the computer, and a component per sensor that reads the state with `{{ value_json.<id> }}`. |

The discovery goes out again whenever it changes (a sensor appears, or Activity's icon follows Busy and Idle), on every connection, and when Home Assistant restarts and says `online` on `homeassistant/status`. familiar reconnects by itself, and while it can't reach the broker the menu says why.

**Entity IDs** are `<platform>.<entity_prefix>_<sensor>`, e.g. `sensor.office_pc_cpu_temperature`, the IDs mobile_app gave them. So a computer moving from mobile_app keeps its entity IDs, and with them its dashboards, automations and history, if its prefix is the one its entities have now: `--entity-prefix office_pc`. The prefix is a slug of the name unless set. Home Assistant only uses the ID when it first adds an entity (it's discovery's `default_entity_id`), and adds `_2` when the ID is taken, so move a computer over in this order:

1. In Home Assistant, delete the computer's Mobile App entry (Settings › Devices & services › Mobile App). That removes its entities, and familiar, finding its registration gone, stops.
2. `familiar setup --mqtt-url … --name … --entity-prefix <prefix> --mqtt-password-stdin`, then `familiar install` to start it again.

An entity that got `_2` anyway can be renamed in its settings.

## AI engines

familiar also reports this computer's local model servers: what's loaded, how full its context is, how fast it reads a prompt (prefill) and writes a reply (decode), its time to first token and its token counts. On a Mac it also reports the router that LocalAI runs there, with each call it carries, and what the agent harnesses' conversations (Hermes, OpenCode, claude-local, codex-local) are doing. It reads them in the background, once a second while a server is busy and every 5 seconds otherwise (the router every 15, the conversations every 3 while one is active and every 15 otherwise); each reading copies what was last read, so a slow server never holds one up.

**GET only, never loads a model.** On these servers the wrong request loads one: a swap.py front hands any path it doesn't handle to its default model, a llama.cpp router loads a model it's asked about by name, and the Mac's router forwards any other path as a model call. So familiar only sends `GET`, for a fixed list of paths per kind of server and never a query string. It follows no redirects, waits at most 2 seconds and reads at most 4 MB.

| Kind | Paths it reads |
|---|---|
| `swap` (LocalAI's swap.py front) | `/swap`, `/stats`, `/v1/models`, `/health`, `/slots`, `/metrics`, `/props` |
| `ollama` | `/v1/models`, `/api/version`, `/api/ps`, `/api/tags` |
| `llama` (a llama-server) | `/v1/models`, `/health`, `/props`, `/slots`, `/metrics` |
| `llama-router` (Hermes's llama.cpp) | `/v1/models`, `/models`, `/health` |
| `llama-child` (the server Hermes's llama.cpp starts for a loaded model) | `/props`, `/slots`, `/metrics` |
| `router` (LocalAI's router on the Mac) | `/router/state` |

A front is asked `/swap` on every read and `/stats` every 5 seconds. Only while it has a model loaded is it asked anything else: `/health` every 5 seconds, which names the server behind it, and what that server reports: PolyStrata's `/metrics`, `/slots` and `/props`, llama-server's `/props`, `/slots` and `/metrics`, or the MLX server's `/slots` (and `/props` once a minute, in case it was a llama-server whose `/props` failed). If the model unloads in between, the front answers those itself and loads nothing. With LocalAI's request timings, `/swap` also gives each request's tokens and timings as the reply ended: those are the front's records (`source: front`), and its totals are the engine's, counted across models since the front started.

**Discovery.** Besides the servers in `ai_engines`, familiar looks on fixed ports on this computer, never a scan: Ollama on 11434, the fronts on 11435 (rgb's) and 18441 (the Mac's), and on a Mac the router on 11430. Hermes's llama.cpp changes ports, so it's found from `base_url` in `~/.hermes/runtimes/llamacpp/server.json`, which must name this computer. The first request to a port is `GET /v1/models` (to the router, `/router/state`), and nothing else is asked until the answer has the shape of the kind expected. A port that answers like something else is logged once and asked only `/v1/models` again, once a minute; where the router was expected, it's asked nothing ever again, since `/router/state` is a path swap.py would load a model for (no path is safe on both), and nor is one that takes over 2 seconds to answer it (the router answers at once; a swap.py would be loading a model). Empty ports are tried again every minute. A model Hermes has loaded runs in a server of its own, whose port comes from `/models` and must be on this computer. Nothing else is ever sent to the router's port: a configured server there, or a `server.json` or `/models` that names it, is left alone, and familiar logs why.

**Sensors.** Each server is `ai_<name>`: `ai_ollama`, `ai_front`, `ai_hermes`, or a configured server's own name. It gets every sensor its kind can fill, from its first reading, unknown until it has a value, so Home Assistant is told about them once:

| Sensor | |
|---|---|
| `<server>` (`Ollama`, `Model front`, `llama.cpp`, `Hermes llama.cpp`) | `off`, `paused`, `loading`, `unloaded`, `idle` or `busy`. Attributes: `kind`, `backend`, `version`, `url` (host:port), `default_model`, `paused`, `queued`, `error`, and up to 12 `models` with their sizes |
| `<server> busy` | on while a request runs. Ollama says nothing live itself, so it has this only when the Mac's router carries its calls |
| `<server> model`, `model size` | the loaded model, and its size in GB. Attributes: `params`, `quant`, `family`, `context_train`, `file`, `expires_at` |
| `<server> context`, `context used`, `context fill` | the window, the tokens in use, and % |
| `<server> prefill speed`, `decode speed` | tok/s, from the last request. Attributes: `mean_10m` (the model loaded now), `mean` (since the server started: behind a front, PolyStrata's or llama-server's own totals, so the model loaded now, as last read; behind a llama-server started without `--metrics`, the front's timed requests across its models; behind the MLX server, which times nothing, none), `source` (`engine`, `front`, `router` or `sampled`), `model`, `at`. A request that was cut off, or that familiar lost sight of when its server stopped answering, is kept with `incomplete` and its speeds never count |
| `<server> first token`, `cache hit` | the last request's seconds to its first token, and % of its prompt served from cache. A front's record keeps its own; where it has none (a first byte the front saw before the prompt was read, an empty first delta, is no first token), it takes the time familiar saw the first token come, where it followed the request. A request familiar first saw already writing has no time to first token |
| `<server> prompt tokens`, `output tokens`, `requests` | totals since the server started (a front: since it started, across models). A llama-server counts no requests |
| `AI <server> detail` | every server: how many of its last requests the snapshot has, at most 12, with them as attributes (`recent`: source, model, times, tokens, speeds, time to first token, cache hit, finish, effort, status, incomplete), read from `familiar/<device_id>/ai` |
| `Router`, `Router calls in flight`, `Router calls`, `Router fallbacks`, `Router errors`, `Router hosts down`, `Router first token` | the Mac's router: `off`, `idle` or `busy` (attributes `hosts`, `down`, `error`), calls now and since it started, fallbacks and errors since familiar started, hosts down, and the newest call's time to first token |
| `AI router detail` | calls in flight, with 15 calls as attributes (`calls`: those in flight, then the newest finished, each with `live`), read from `familiar/<device_id>/ai/calls` |
| `Hermes sessions`, `OpenCode sessions`, `claude-local sessions`, `codex-local sessions` | on a Mac, for each harness found there: sessions active in the last 15 minutes and not ended, subagents apart. Attributes: `sessions_24h`, `subagents_active`, `model`, `error` (unknown when its store can't be read) |
| `<harness> context used`, `context fill` | the latest active session's, as of its last call. Attribute: `window` |
| `<harness> status` | what its latest session (subagents apart) is doing: `generating`, `waiting`, `tools`, `idle` or `stale`, an enum. No attributes, so its history is small |
| `AI <harness> sessions detail` | sessions active, as `<harness> sessions`, with its last 12 sessions as attributes (`sessions`: id, subagent, title, agent, status, since, model, project, updated, active, turns, calls, context), read from `familiar/<device_id>/ai/sessions` |

Names and icons never change with the state, and nothing is made per model or per session, so the device's entities stay fixed. A sensor whose value isn't known this time (no model loaded, no active session) shows as unknown.

The `AI … detail` sensors carry the detail behind the others, change with every call, and have no statistics; the sensors whose history and statistics matter (`requests`, `Router calls in flight`, the statuses) carry none of it. Their names start with AI, so their entity IDs end up as `sensor.<entity_prefix>_ai_…_detail` (`sensor.office_pc_ai_router_detail`, `sensor.office_pc_ai_model_front_detail`, `sensor.office_pc_ai_claude_local_sessions_detail`; with `_2` after, where Home Assistant found the ID taken), and one glob leaves them all out of Home Assistant's recorder, which would otherwise write a row of up to 15 KB each time one changes, as often as once a second:

```yaml
recorder:
  exclude:
    entity_globs:
      - sensor.*_ai_*_detail*
```

Their templates trim them to stay under the 16 KB of attributes the recorder keeps anyway, with every field at its longest, as long as ids and the names of models, hosts and folders are plain ASCII, as they are on these machines (their limits count characters, and in another script a character can take 4 bytes); titles are counted at 4 bytes a character. Past 16 KB the recorder keeps the state and drops the attributes.

**Topics** (MQTT only; the ACL above already allows them):

| Topic | |
|---|---|
| `familiar/<device_id>/ai` | The snapshot, `"v": 1`: each server's state, models, context, what it's doing, its last requests, totals, speeds and speed history; and the router. A request carries its HTTP `status` when that wasn't 2xx (the front's and the router's records) and, from the router, the `api` it spoke. Retained, QoS 1, with each reading and when a request ends, at most every 5 seconds. |
| `familiar/<device_id>/ai/live` | `"v": 1`: each server's phase (`prefill`, `decode` or `idle`), its current request and speeds, and in the message when a request ends, that request (`ended`). While a prompt is read, the current request's `prompt_tokens` is the prompt's size where the server says (PolyStrata, llama-server), so `read_tokens` of `prompt_tokens` is how far it has got. QoS 0, not retained: once a second while any server is busy, once more when none is, and when a request ends. A snapshot sent when a request ends already has it. |
| `familiar/<device_id>/ai/calls` | The Mac's router's calls, `"v": 1`: those in flight (`live`) and its last 30 (`recent`, newest first). Each has its id, times (`start`, `first` byte, `end`), the client's `agent` (its user-agent's product: `claude-cli`, `node`), `method`, `path` (without its query string) and the `api` it speaks (`chat`, `anthropic`, `responses`, `ollama` or `other`), the model `requested` and the one served (`model`), the router's `host` (`rgb`, `mac`, `mac-mlx`, `mac-llama`), `effort`, `fallback` (why, one line of 80 at most), `status`, `events`, `bytes`, `finish`, `out` (characters of answer and of thinking: counts, never the text), `usage` (`prompt`, `cached`, `output`, `prompt_ms`, `decode_ms`), `error` (one line of 120 at most) and `sampled` (the sampling settings the router added). Retained, QoS 1: when the calls change, at most once a second, and at least once a minute while the router answers; once more with none in flight when it stops. |
| `familiar/<device_id>/ai/sessions` | A Mac's conversations, `"v": 1`: per harness, its active sessions and the latest one's context; per session updated in the last day (newest first, at most 50), its harness, id, parent, `title`, `agent`, what it's doing (`status`, `since`), model, origin (host:port), project folder, times, turns, calls, tokens (`in`, `out`, `cache_read`, `cache_write`, `reasoning`), context (`used`, `window`, `fill`), compactions and last call. Retained, QoS 1: when they change, at most every 2 seconds, and with each reading. |
| `familiar/<device_id>/ai/turns` | The harnesses' own model calls, `"v": 1`, newest first, at most 80: each one's harness, session, model, origin, `start`, `first` (token, where the harness says), `end`, `prompt`, `cached` and `output` tokens, `finish` (`interrupted` for one that never finished: a later call came, or the user interrupted it; `error` for one that failed), `done` and `agent`. Retained, QoS 1, with the sessions. |

**Conversations** are read on a Mac every 3 seconds while any is active (updated in the last 15 minutes and not ended) and every 15 otherwise, from each harness's own store. Each session's **status** is ai-dash's: `waiting` while a call is out and no token has come back, `generating` from its first token until it ends, `tools` after a call that ended on a tool call (or while OpenCode says the session is busy) until the next goes out, `idle` after one that ended with a stop (or once the session ended), and `stale` when it has been waiting, generating or at its tools for 15 minutes; `since` is when that began. Its **title** is one line, its whitespace collapsed, at most 120 characters; a session without one has none. A subagent's title is the start of the prompt it was delegated (claude-local and codex-local), which the model that delegated it wrote.

- **Hermes** (`~/.hermes/state.db`) and **OpenCode** (`~/.local/share/opencode/opencode.db`): with macOS's `sqlite3 -readonly`, through a read-only address, with fixed `SELECT`s that return only numbers, ids, model names, agent names, the server's address, the folder's name and the session's title. No other message text leaves SQLite. A store is asked again only when its database or its write-ahead log (`-wal`) has changed size or time since it was last asked, when 5 minutes have passed, or when its files had changed less than 2 seconds before it was asked (a file system's clock can be too coarse to tell two writes in a row apart), so a quiet store costs no `sqlite3` at all. Its turns are a second query; when that fails it's logged, and the harness's sessions stand without an error. Their windows come from Hermes's `config.yaml` (of which only `context_length`, `api`, `base_url` and `default` are kept) and `context_length_cache.yaml`, and from OpenCode's `opencode.json` (only `baseURL` and `limit.context`). A Hermes session's context used is its last call's prompt, as Hermes itself measures its context (`_usage_anchor` in the session's model config). Its title is `sessions.title`, its agent its `source` (`cli`, `api_server`…), and Hermes records a call only when it ends: a session not ended whose last message is a user's or a tool's has one out, whose first token isn't known. OpenCode's title is its session's, its agent the newest call's (`build`, `explore`), and a tool that finished with no newer call means the next one is going out.
- **claude-local** (`~/.claude-local/projects/`): the conversation files changed in the last 12 hours, each read from where the last read stopped. Each line is decoded into ids, times, the model, the stop reason, token counts, compaction sizes, the working folder (of which only its name is kept, or `~` for the home folder, whose name is the account's), whether a prompt is claude-local's own (`isMeta`), whether a reply is its own report of an API error (`isApiErrorMessage`), whether a prompt is the summary a compaction left (`isCompactSummary`, which asks nothing and is never the title) and a request's query source (`sdk`, `agent:builtin:Explore`, the agent), and nothing else, but for what a user's line is: a tool's result (its content isn't decoded), claude-local's markup for a local command or a shell one and their output (`<command-name>`, `<local-command-stdout>`, `<bash-input>`…), its note that the user interrupted it (`[Request interrupted by user…]`), or a prompt. A command whose prompt goes to the model (a skill), which it writes `<command-message>` first, counts as a prompt. A prompt's text is looked at only for that, and kept only as the title, the first prompt's. A prompt or a tool's result after the last call that finished means the next one is out (claude-local records a call once its reply starts); markup means none is. A tool's result also ends a call none of whose lines said why it stopped: on a tool call. An API error is a turn of its own (`finish` `error`, no tokens), after which the session is idle; so it is after the user interrupts it, and a reply that never finished, followed by a prompt or that note, is `interrupted`. The window is `CLAUDE_CODE_MAX_CONTEXT_TOKENS` in `~/.claude-local/settings.json`.
- **codex-local** (`~/.codex-local/sessions/`, Codex's rollout files): read the same way. Of each line only the session's id, parent (a subagent's), working folder (its name) and provider, the model, the token counts and window Codex reports, the turns' times, whether a turn failed (not its message) or was interrupted (`turn_aborted`, not its reason), compactions, and the type of each item the model and its tools write (and a message's role) are decoded, but for the first message the user wrote (not what Codex adds: `<environment_context>`, AGENTS.md's instructions), the title; the instructions, other messages, tool calls and their output are not. While a turn runs, its status follows those items: waiting from the turn's start or a tool's output, generating from the model's first output, tools from a tool call. Esc ends a turn without its `task_complete`: the session is idle from the `turn_aborted`, and a call it had out is an `interrupted` turn. A fork is its own session (the first `session_meta` in its file), whose counts include the history it copied from its source, and a reverted conversation that goes on in a second file is one session. Its tokens are each call's own usage added up; its context used is its last call's prompt, the whole window when the server has said it's full, and after a compaction Codex's estimate of what's left. The server (`origin`) is the session's provider's `base_url` in `~/.codex-local/config.toml`, the only key read there.

**Settings**, in `config.json` or as variables:

| Setting | Variable | |
|---|---|---|
| `ai` | `FAMILIAR_AI` | report the model servers. On unless `false` |
| `ai_probe` | `FAMILIAR_AI_PROBE` | look on the usual ports, and for Hermes's server. On unless `false` |
| `ai_engines` | `FAMILIAR_AI_ENGINES` | servers to read besides those: `[{"name": "gemma", "kind": "llama", "url": "http://127.0.0.1:8080", "context": 65536}]`, or `gemma=llama@http://127.0.0.1:8080,…`. The kind is `swap`, `ollama` or `llama`; the address is the server alone, with no path or password, and not the router's port; `context` is the window, for a server that doesn't say |
| `ai_sessions` | `FAMILIAR_AI_SESSIONS` | read the agent harnesses' conversations. On a Mac unless `false`; nowhere else |
| `ai_poll_seconds` | `FAMILIAR_AI_POLL_SECONDS` | how often a busy server is read, 1 to 5 seconds (outside that, the nearest, with a warning). 1 |
| `ai_dashboard_url` | `FAMILIAR_AI_DASHBOARD_URL` | what the menu's AI line opens, e.g. ai-dash at `http://monochrome:7788` |

A wrong `ai_engines` entry turns off only that server: familiar logs why (without the address) and reports everything else. An `ai_poll_seconds` outside 1 to 5 is only clamped, and the warning says so.

`familiar ai` prints the snapshot once and sends nothing; it needs no setup. `--watch` prints it every 2 seconds, and `--sessions` prints the conversations instead (every 15 seconds with `--watch`). `familiar once` prints the snapshot after the reading. The menu has one AI line, for the busiest server: "AI: Qwen3.6 decode 42 tok/s · 31% of 131K".

**Privacy.** familiar keeps, logs and sends metadata only: counts, sizes, times, ids, model and agent names, addresses and folder names (a folder's name, never its path), and each conversation's title, which helps tell them apart (Hermes and OpenCode write theirs from the first prompt; claude-local's and codex-local's are the first prompt). No other prompt or reply text: of a reply, the router's calls give only how many characters it had. The errors it publishes name a file, never its path; the router's are its own, one line each. Hermes's server key is read from its `server.json` only when that server answers 401, is kept in memory, goes only to a server of Hermes's that has answered 401 (its own, and the model server it started on this computer), and is never logged.

## Container

```yaml
services:
  familiar:
    image: ghcr.io/oliviacpu/familiar:latest
    restart: unless-stopped
    network_mode: host          # the host's own network traffic
    runtime: nvidia             # optional: NVIDIA GPU load, temperature, memory and power
    read_only: true
    volumes:
      - ./mqtt_password:/run/secrets/mqtt_password:ro   # readable by the image's user, 65532
      - /srv/storage:/srv/storage:ro                    # any other drives to report
    environment:
      FAMILIAR_MQTT_URL: tcp://192.0.2.10:1883
      FAMILIAR_MQTT_PASSWORD_FILE: /run/secrets/mqtt_password
      FAMILIAR_NAME: server
      FAMILIAR_ENTITY_PREFIX: office_server            # keep the entity IDs it has
      FAMILIAR_DISKS: /srv/storage
      NVIDIA_VISIBLE_DEVICES: all
      NVIDIA_DRIVER_CAPABILITIES: utility
```

With MQTT the container needs no settings file. These set it up:

| Variable | |
|---|---|
| `FAMILIAR_MQTT_URL` | the broker, `tcp://host:1883` (`ssl://host:8883` for TLS) |
| `FAMILIAR_MQTT_USER` | default: the device ID |
| `FAMILIAR_MQTT_PASSWORD_FILE` | a file holding the password, such as a container secret; it wins over `FAMILIAR_MQTT_PASSWORD` |
| `FAMILIAR_MQTT_PASSWORD` | the password itself |
| `FAMILIAR_NAME` | the device's name in Home Assistant |
| `FAMILIAR_DEVICE_ID` | default: a slug of the name |
| `FAMILIAR_ENTITY_PREFIX` | default: a slug of the name |

For mobile_app instead, mount the `config.json` that `familiar setup` wrote (it holds the webhook) and set `FAMILIAR_CONFIG` to it, with `FAMILIAR_URL` for Home Assistant's address.

In a container `/` is the host's main drive (through the container's own filesystem). Other drives are only visible when mounted.

## How it talks to Home Assistant

Over MQTT, a computer holds the broker's address and its own broker user and password. With an ACL like the one above, that user can write only this computer's topics. With mobile_app, it holds only Home Assistant's address and its own webhook ID, which can update that computer's sensors and nothing else. Either way the secret stays out of the log and the menu. Use an address that works wherever the computer goes (for a laptop, one that's reachable away from home).

## CPU temperature on Windows

Windows gives ordinary programs no access to the CPU's temperature: it is in CPU registers only kernel code can read. familiar asks the signed [PawnIO](https://pawnio.eu) driver, which LibreHardwareMonitor and Fan Control also moved to after Microsoft blocked WinRing0. It uses PawnIO's official modules, which can only read a fixed list of registers:

- **Intel:** TjMax from `IA32_TEMPERATURE_TARGET` (`0x1A2`), minus the package readout in `IA32_PACKAGE_THERM_STATUS` (`0x1B1`).
- **AMD Zen:** SMN `0x59800`, read the way Linux's k10temp does.

Without PawnIO or administrator rights it reports everything else.

- `pawnio/IntelMSR.bin` and `pawnio/AMDFamily17.bin`: from [PawnIO.Modules 0.2.11](https://github.com/namazso/PawnIO.Modules/releases/tag/0.2.11), LGPL-2.1 (`pawnio/COPYING`).
- `PawnIO_setup.exe`: [PawnIO.Setup 2.2.0](https://github.com/namazso/PawnIO.Setup/releases/tag/2.2.0), signed by namazso. It isn't kept in git; the workflow downloads it and checks its SHA-256 (in `.github/workflows/release.yml`). For a local Windows build, put it in `pawnio/` the same way.

## Icon

The cat is [Fluent UI System Icons](https://github.com/microsoft/fluentui-system-icons)' `animal_cat_28_filled` (MIT). `icons/render.py` renders `icons/familiar.svg` to the macOS menu bar template, the Windows `.ico` and the Linux PNG.

## Building

`.github/workflows/release.yml` runs on every push. It tests, then builds a universal macOS binary (on a Mac runner, because the menu bar icon needs Apple's compiler), the Windows `.exe` (`-H=windowsgui`, so no console window), Linux binaries and the container image. On `main` it also publishes the release, with `SHA256SUMS` signed by `cmd/familiar-sign` using the `FAMILIAR_SIGNING_KEY` secret.

Locally, without installing Go: `docker run --rm -v "$PWD:/src" -w /src golang:1.27 go test ./...`

The parsers for each OS's tools and data (`nvidia-smi`, `typeperf`, `ioreg`, `pmset`, `diskutil`, NVMe and SATA SMART) are in `parse.go` and `health.go`, so their tests run anywhere.
