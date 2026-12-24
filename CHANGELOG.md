# Changelog

All notable user-facing changes to CLIO Kit are documented here, newest first.

## 2.15.1 - Unreleased

CLIO Kit 2.15.1 fixes Windows confined-launch cache access, warm-start locking,
durable user storage for Geo and Slicer, ParaView offscreen renderer failure
diagnostics, and MCP Registry publication for changed-only releases.

- **Windows launcher component cache ACLs and warm Python starts**: component
  installation preserves inherited Windows directory DACLs across staging moves
  and repairs already-verified caches so confined AppContainer processes can read
  prepared components without reporting `"Cached component is damaged"`. Prepared
  Python environments record a verified `.built.json` marker and launch their
  installed entry point directly on warm starts, avoiding `uv sync`,
  `uv cache prune` and `uv-cache/.lock` opens inside confined launches.
- **ase 1.0.1 and decimer 1.0.1 honour `CLIO_KIT_CACHE_DIR`**: calculator
  environments (`ase`) and downloaded model weights (`decimer`) fall back to
  `CLIO_KIT_CACHE_DIR` after their server-specific overrides before using
  `platformdirs`, preventing `WinError 5` writes to inaccessible user-profile
  AppData folders under confinement.
- **geo 2.4.3 and slicer 1.0.1 separate durable user data (`CLIO_KIT_DATA_DIR`)
  from disposable caches**: saved globe views and slices persist under
  `CLIO_KIT_DATA_DIR` (after `GEO_MCP_GLOBE_DIR` / `SLICER_MCP_HOME`), keep
  explicit homes strictly isolated unless `CLIO_KIT_LEGACY_DATA_FALLBACK=1` is
  set, resolve each slice record and its layer/G-code files as one atomic unit,
  avoid rewriting files on read-only globe reopen, and fix doubled blank lines
  in Windows slicer CSV exports.
- **paraview 3.3.22 reports missing offscreen OpenGL renderers immediately**:
  offscreen renders detect a missing renderer and fail fast with `[no_renderer]`
  and actionable Mesa/driver guidance instead of stalling.
- **MCP Registry publication (#456)**: `scripts/publish_mcp_registry.py`
  handles changed-only releases cleanly, publishes missing versions from partial
  releases alongside newly bumped servers, distinguishes already-published
  versions from true drift, and refreshes OIDC authorization before publication.

## 2.15.0 - 2026-12-20

A new slicer3d server lets a person and an agent segment one image volume
together in 3D Slicer: the person paints in a live view inside the chat while
the agent scripts the same scene. paraview's live views keep drawing through
narrow panels, dropped links and rejoins, and say plainly why a run ended. hdf5
and slurm take fixes for a flag that was ignored and a queue that failed to
list.

- **slicer3d 1.0.0, 3D Slicer segmentation on a shared scene**: the server runs
  3D Slicer's core (trame-slicer) with no window and shows its segmentation page
  in an MCP Apps view (`ui://slicer3d/view`). The agent's scripts act on the scene
  the person paints in. The core is installed into its own environment on first
  use, never with the server, and an engine can be named by its endpoint record
  so a later call reaches it after a restart or a moved forward. On a machine
  with no GPU the engine renders with Mesa: llvmpipe on Linux, and on Windows
  the Mesa OpenGL driver described in the server's README. macOS is not yet
  verified (#454).
- **slurm lists queues that hold a pending array**: squeue prints an array's
  waiting tasks as one row such as `12345_[1-10%2]`. `slurm_list` and the
  cluster queue view refused that id and failed the whole call; they now report
  it. Describe and cancel still take a single job id.
- **hdf5 `--data-dir` takes effect**: the flag was read after the configuration
  was built, so the server scanned the default directory instead. It now
  overrides `HDF5_MCP_DATA_DIR`.
- **paraview 3.3.21, honest slice rendering, midspan slice origin and run-ended views**:
  `_deliver_for` no longer forces `RemoteRenderThreshold = 0.0` for growing
  sources on a joined pvserver, and `geometry_mb()` measures each visible
  object's represented geometry rather than counting the full 3D dataset behind
  an `Outline`. Descriptor `Slice` views now set `SliceType.Origin` to the
  data's centre instead of leaving it at `[0, 0, 0]`. In `view.html`, clearing
  `serviceUrl` after a run finishes keeps the last frame and reports plainly
  that the run ended (localized in `en`, `es`, `ja`, `el`), while a run waiting
  for its service stays in `waiting` instead of reporting a host failure.
- **paraview 3.3.20, terminal open failures report to the host as stopped**:
  when the view could not open for good (no ParaView service from the host, an
  unparseable service URL, a tool error from `open_view`, or a failed
  `ui/initialize`), it only showed the reason in its own banner and never sent
  `ui/update-model-context`, leaving the host header on Drawing and the model
  context without the failure reason. Every terminal open failure now stops any
  pending load or retry, hides the frame, and reports `link_state: "stopped"`
  with `drawn: false` and the same English words (preserving the app's own
  error text when present) so the header, banner and model context agree.
- **paraview 3.3.19, a view's banner is one bar at every width and in every
  language**: while ParaView was rejoining, the "Stop reconnecting" button
  hung below the banner and over the stage's top-left corner. The button was
  an inline element after the words, so once the words filled the line it
  wrapped onto a line of its own under them. The kept picture also lay under
  the whole banner, and a host's snapshot draws pictures over boxes, so it
  showed only the banner's top and the button seemed to hang over the
  picture. The banner is now one flex bar: the words wrap beside the button,
  which stays inside the bar on the right, and its own label wraps only in a
  narrow pocket. A kept picture is cut below the bar and keeps its place, so
  nothing overlaps it. A picture without a place (the front's copy, for a
  view loaded again) is sized to its own fitted box rather than stretched
  into the stage.
- **paraview 3.3.18, a live view lands on the latest step at once and keeps
  its picture in place**: a view opened, reopened or rejoined on a growing source
  first replayed the run from step 1 at about 10 steps a second, so on a long
  series the person watched old steps for minutes. The replay was a
  presentation feature (show the run's history when a view first connects); it
  filled no cache and nothing depended on it. It is removed: the view goes
  straight to the latest step and follows from there, and earlier steps stay
  reachable through the time controls. While ParaView was rejoining, the kept
  picture sat lower than the live one, with a dark band at its side: the
  banner pushed the stage down, and the copy held only ParaView's canvas, not
  the page around it. The bridge now keeps a copy of the whole page, and while
  a picture is kept the banner lies over it, so the picture stays where the
  live one was.
- **paraview 3.3.17, a view whose path is down shows only its banner and
  picture**: while ParaView's node half was being started again, the page showed
  the host's own error under the banner ("proxy error: Cannot connect to host
  …"). The view reloaded its frame without checking first. The host answered
  that reload with an error document, and the frame took it in, hidden only by
  `visibility`. A host snapshot that reads into frames then painted that text
  over the kept picture. The view now asks for ParaView's page before loading
  it: a refused page stays out of the frame, and view_status tells the agent
  the HTTP status in the app's own words. When a host's error carries no CORS,
  the front says whether ParaView is back, and the frame loads only then. A
  rejoin, a forward that dropped, a node half that was gone and a pvserver
  that ended all leave the same banner over the kept picture. The front also
  keeps each view's last picture, so an ended view that is loaded again shows
  it under its reason instead of an empty stage.
- **paraview 3.3.16, a rejoin keeps its picture and an end says why in plain
  words**: while the banner read "Reconnecting… (try 1)", a large "Connection
  closed" stood over the scene. When the view's status line appeared, it
  shortened the stage, so the page that had lost its pvserver loaded one last
  frame at the new size. It reported that frame as a new picture, and the view
  dropped the last picture it kept, uncovering trame's own notice. A page whose
  link or pvserver went now reports no more pictures and hides trame's notice,
  and the view takes that page out of the stage behind the kept picture until
  a rejoined page draws. An ended view showed the person the agent's guidance
  (open_view, the serve's status, guesses at the cause). view_status now gives
  a reason with its facts, and the page words it in the person's language
  ("The pvserver at … has accepted no connection for 138 s, so it seems to
  have ended."); the agent's full text still goes to the host.
- **paraview 3.3.15, a view follows its pvserver, not the run beside it**: in
  the Wing take, every ParaView tab read "Stopped — Reconnecting" while the
  pvserver job still ran. Relay retired its idle fleet connection, which cut
  the forward to the pvserver for a few seconds. The node half saw its
  pvserver connection close and told the page, which stopped the view for
  good, so the front never tried to join again. Now the page asks the front,
  which joins the pvserver again with the same scenes and says each try. A
  join that finds nothing at the address is tried again until the address has
  refused for the start-stall time (120 s by default); one whose address takes
  connections is tried for as long as it does. A changed or cleared connector
  still ends the view at once. A join again no longer takes over the node half
  that lost its pvserver while it shuts down, and a tool call made during a
  join waits with progress every 2 s instead of in silence.
- **paraview 3.3.14, a narrow view shows the whole dataset**: at 360 px a
  square field was cut off on the right, while at 492 px it fit. ParaView fits
  a camera for the view's width and height at the time of the fit; the fit was
  made at a wide size and nothing fitted it again when a narrower page showed
  the view, so the picture kept the wide fit's height and lost its sides.
  Automatic fits are now made at the size of the page that shows the view, and
  a page of another shape fits a camera nobody placed again, in both remote
  and browser rendering. A camera the person turned or the agent placed stays
  as it was.
- **paraview 3.3.13, a view draws at any panel width**: in the Wing take, a
  view on a live pvserver showed "Nothing drawn" in a 492 px panel and drew
  only once widened. A page's picture waited until no view's follow asked for
  a turn; with several views following growing sources over a slow link one
  always did, so a page opened at a new size never got its picture. Pictures
  now take turns with the follow, at most one background turn apart. A
  picture the follow pushed at the view's old size no longer counts as shown
  when its shape differs from the panel's, so the page asks again for one
  drawn at its own size instead of keeping a letterboxed strip.
- **Pillow ImageMath advisory reviewed**: Pillow has no fixed release for the
  ImageMath divide of INT32_MIN by -1 (CVE-2026-137940, GHSA-rr9w-vmjp-9cg9).
  No server and no package that brings Pillow in evaluates ImageMath
  expressions, so the audits of the servers that lock Pillow list the advisory
  as reviewed.

## 2.14.0 - 2026-12-08

Agents can now watch a run as it happens and know what the person sees:
paraview opens a live view on a source that is still being written, joins a
pvserver inside a cluster job, follows each new step and reports which frame
the person was shown. A new clio-core-skills collection teaches agents to
compose and extend CLIO Core. Tools that reach files, hosts or the network are
held to safe defaults, tools that run a package's code ask before they run, and
a slow remote fails with a typed error inside a bounded time. This release also
carries the changes prepared as 2.13.1, which was never tagged.

Behaviour changes to check before upgrading: pandas and parallel-sort open
files only under allowed folders, servers started with HTTP transport listen on
127.0.0.1, web, geo and clio-agentic-search refuse private or unlisted hosts by
default, and a few tools lost `readOnlyHint`, so clients ask before running
them. Each entry below names the setting that restores the old behaviour.

- **pandas 2.4.2 and parallel-sort 2.3.4 open files only in allowed folders**:
  a tool's file paths must be under the server's working directory, under
  `CLIO_KIT_ARTIFACTS` when it is set, or under the folders listed in
  `PANDAS_MCP_ALLOWED_ROOTS` or `PARALLEL_SORT_MCP_ALLOWED_ROOTS` (separated by
  `:` on Linux and macOS, `;` on Windows). Hidden files and folders below them
  are not opened, and a path outside them, including through a symbolic link,
  is refused before the tool runs. List your data folders in the variable to
  keep reading them (#442).
- **pandas filters rows without `DataFrame.query` and no longer reads HDF5**:
  row filters, including the size guard's narrowing of a large file, run
  through the server's own comparison parser, so a filter can no longer run
  Python (#438). `read_hdf` can run code stored in the file, so pandas refuses
  HDF5 and points to the hdf5 server (#441).
- **HTTP transport listens on 127.0.0.1 by default**: a server started with
  `--transport http` binds loopback instead of `0.0.0.0`. Pass
  `--host 0.0.0.0` to serve other machines (#439).
- **web 2.1.7 and geo 2.4.2 reach only public hosts**: `fetch` checks the
  address where it connects, so other spellings of a private address and names
  that resolve to one are refused, and each redirect is checked again
  (`WEB_ALLOW_PRIVATE_HOSTS` allows them) (#444). geo's `query_arcgis_features`
  refuses loopback and private hosts unless `GEO_ALLOW_PRIVATE_HOSTS` is set,
  does not follow redirects to another host, and no longer claims to be
  read-only, since it writes a GeoJSON file (#443).
- **ndp 2.2.11, one time budget per request**: an NDP request and its retries
  share `NDP_REQUEST_BUDGET_S` (default 30 s). A remote that does not answer
  fails at once with a typed `remote_timeout` error that names the URL and the
  variable that sets it; connection failures and HTTP 5xx are retried only
  while the budget lasts. A hung endpoint used to take 93 s or more and end
  with an untyped error (#393).
- **hdf5 2.3.2 parses batch-read slices**: slice text in a batch read is parsed
  instead of evaluated (#437).
- **jarvis 3.7.8 refuses step config keys that collide with the step tools'
  own arguments**, such as `target`, instead of silently taking one of the two
  (#391).
- **plot 2.2.9 applies `max_rows` while reading**: `plot_timeseries` stops
  reading at `max_rows` and says when the series was truncated (#392).
- **clio-agentic-search closes CORS by default and checks the Host header**:
  set `CLIO_CORS_ORIGINS` to allow browser origins and `CLIO_ALLOWED_HOSTS` to
  accept names besides loopback; when `CLIO_API_TOKEN` is set, every request
  except `/health` must send it as a bearer token (#445).
- **Servers whose HTTP transport changed** also take a patch release: adios
  2.3.3, arxiv 2.2.9, chronolog 2.0.7, compression 2.2.9, darshan 2.2.9, lmod
  3.0.5, node-hardware 2.3.4, parquet 2.3.2, seismology 2.3.5, slurm 3.1.2,
  spack 3.0.1 and terrain 2.3.1.
- **Locked dependencies carry current security fixes**: the 28 server locks
  and clio-agentic-search's lock that held filelock 4.2.12 take 4.3.3, web
  takes lxml-html-clean 0.4.7 and copernicus takes semver 3.2.1. PyTables has
  no fixed release for its HDF5 attribute unpickling (CVE-2026-134019); pandas
  only writes HDF5, so its audit lists that advisory as reviewed.
- **paraview 3.3.12, a viewer count of 0 says it is read live**: in the Wing 2
  take, `scene_state` read "0 viewer(s) connected" while no CLIO window showed the
  view yet, and the agent could take one such read as final. With no viewer
  connected, `open_view`, `scene_state` and `capture` now add that the count is
  read live: a page that shows the view, or one reconnecting after a reload,
  counts as soon as it connects, so the agent reads again before concluding
  nobody sees it.
- **paraview 3.3.11, a view opened before the first step waits for it**: in the
  Xcompact3d wing take on a cluster, `open_view` opened the solver's ADIOS2 BP5
  folder after the writer had made its first files but before its index existed.
  ParaView's VTX reader failed to read it, and asked for data after that, it
  ended the pvserver and the person's view. `open_view` now waits for a growing
  source's first whole step in every form it reads: a BP output with no index
  yet, an empty file or folder, a BP4 index with no step, or a file still being
  written. A stream reader (the ADIOS2 VTX reader, Fides) that finds no step is
  removed before anything asks it for data, growing or not, and `open_view` says
  no step can be read yet.
- **paraview 3.3.10, a step caught mid-write never takes the view down**: on the
  Xcompact3d wing runs on a cluster, the solver named each new step in its ADIOS2
  BP5 index before the pvserver's node saw all of that step's bytes on the shared
  file system. ParaView's reader re-opened the output, waited a few seconds,
  failed, and ParaView crashed with it, ending the person's live view. A growing
  BP5 output is now read through a view kept beside it (links to its files and
  an index of its own) that names only the steps the pvserver's machine can read
  whole. The person sees the last whole step and the next as it lands, and the
  run's folder is never touched. A single file or folder written in place (a BP4
  output, a NetCDF history) is re-read once it has been still for
  `PARAVIEW_FILE_SETTLE` seconds, as file series already were.
- **paraview 3.3.9, the person's view stays linked through long renders**: on
  the OpenSEMBA cluster pilots the node half's loop was held 15 to 25 s by
  renders, scripts and re-reads of a growing source over the relay's forward.
  Every ParaView call holds Python's lock and its pvserver link, so that work
  cannot leave the loop, and the page's websocket heartbeat ran on the same
  loop: its pong was read after the deadline had fired, the live link closed,
  and the panel never got its first frame while the agent's own captures still
  drew. The viewers' links now end in a small helper process (the porter) that
  never runs ParaView, so it answers each page's heartbeat on time however long
  a render takes, and a page that really stopped answering still loses its link.
  The node log names each hold and the work in it. Titles and labels are drawn
  as written: VTK sent any text with a `|` to matplotlib, which read the bars as
  table borders ('Native |E| (V/m)' showed as 'Native E (V/m)') or, where its
  parser could not start, logged "MaskParser is not initialized!" on every
  render; `$...$` is no longer typeset as math. `capture` now returns structured
  `person_view` (`drawn`, `live`, `viewers`, `frames_shown`, `last_frame_age`),
  `scene_state` says whether a picture has been shown, and the view no longer
  reports a blank kept picture or a `live` link before anything was drawn, so
  an agent can tell its own render from a frame the person saw.
- **paraview 3.3.8, a gap in the link to a pvserver is waited out**: when a
  relay serve's link to a pvserver in a cluster job dropped while the job ran,
  the view's join through the still-listening forward failed and the view ended
  as if the pvserver had gone, so the person never saw the run's last frames.
  A join that fails while the pvserver's address still takes connections now
  means the link is down, not the pvserver: the node half and the view say
  ParaView is waiting for the link (`pvserver_link_waiting`), and it joins again
  with the same scenes, 2 s apart and then up to 30 s, with no limit on tries,
  until the link is back or the address closes (the serve ended).
- **paraview 3.3.7, every picture says which frame it shows**: `capture`,
  `export_artifact` and `export_animation` rendered the view's current step, but
  their text never said which one. On a followed series an agent could not tell
  whether a picture was the frame it expected, and ended a live take with "the
  last live screenshot could not be tied to a specific frame". Each picture's
  text now states the shown time and step and, for a file series, which frame of
  how many and its file, as ParaView's reader reports it (`FileNameInfo`), with
  how many newer steps are read and whether the follow has found files on disk it
  has not read yet. An animation names its first and last frames. A file
  holding its own steps (such as a `.pvd`) gives its step; data without time
  says nothing of time.
- **paraview 3.3.6, a restarted server starts its own node half behind a new
  fence**: a server launch shared the ParaView node half another launch had
  started, assuming every launch shares loopback. A sandboxed launch has its
  own network fence (a Windows AppContainer, a Linux network namespace), so the
  new launch's connection to the old node half was dropped, and the link read
  that timeout as a busy node: `open_view` waited, reporting "it is busy (a
  long render holds it)", for as long as the call lasted. The node half now
  records its fence in `node.json` and is shared only with launches behind the
  same fence; launches that share host loopback (macOS, an unfenced launch)
  still share it. Only a reply that does not come is read as busy: a
  connection that cannot be made means the node half is unreachable, and the
  front starts its own node half beside it and restores the scene from its
  saved manifest, leaving the other launch's view running.

- **paraview 3.3.5, the fetched ParaView client is 5.13.3**: clio-kit fetches
  Kitware's ParaView 5.13.3, the newest 5.13 build, where it fetched 5.13.1. A
  client joins any pvserver of its own series (ParaView's handshake names only
  major.minor), so `PARAVIEW_VERSION=5.13.1` is met by 5.13.3 and a site's
  5.13.1 pvservers keep working. A machine that already holds 5.13.1 keeps
  using it while 5.13.3 is fetched in the background, then moves to it; a
  `pvpython` of the series on `PATH` is still used as it is. On Windows the
  build unpacks through extended-length paths, so a cache folder of ordinary
  length no longer passes `MAX_PATH` and stalls the fetch.

- **paraview 3.3.4, a scene reopens on its pvserver's new address**: the server
  kept each scene bound to the pvserver it first opened on for the life of the
  process, so after a relay agent restart moved the serve's forward to a new
  local port, `open_view(scene=..., pvserver=<new address>)` refused with
  `scene_elsewhere` until the server was restarted. A scene is now let go once
  the node half that showed it has ended (it went, lost its pvserver, or was
  being joined again on the old address): any start again on the old address
  is stopped, its last save is waited for, and the scene is restored on the new
  pvserver. A scene whose node half still shows it keeps `scene_elsewhere`.

- **paraview 3.3.3, quick calls during page renders, and reopens that say a
  relay forward moved**: a page's picture asks (on mount, resize, a stale
  image, an app update) each ran a full remote render back to back while the
  node's loop was held, so over a relay forward a `scene_state` waited 98 s
  behind pictures no page still needed. Asks are now noted and one picture per
  view is drawn, the newest, after waiting calls have started; pictures and
  background stages (follow, catch-up) leave the loop free after each other so
  health checks and calls get in between. A first join of a pvserver no longer
  retries a refused address for 60 s: a reopen that replays a saved address
  after a relay agent restart (the forward's local port changed) fails in
  seconds and says to pass the serve's current address. A dropped link's
  rejoin still retries.
- **paraview 3.3.2, slow renders no longer stall tool calls or live series**:
  a viewer page whose picture had not counted as shown asked the node for a
  full fresh render every 1 to 8 s, whether or not its last ask had been
  answered. When one remote render took that long or longer, as over a relay
  forward, the asks queued in the page's connection and ran back to back
  without the node's event loop yielding, so `open_view`, `scene_state`,
  health checks and the growth watcher waited behind them: a series opened at
  its first frame never moved to the frames written after it, and a reopen sat
  unanswered for minutes. A page now asks again only after its last ask is
  answered, gives up after four answered asks per size (with a console
  warning), and each ask yields to waiting calls before it renders. A growth
  check interrupted before its re-read no longer marks the new files as read,
  so the next check picks them up.

- **paraview 3.3.1, view descriptors with `geometry`**: the vendored
  `clio.view-descriptor.v1` schema is clio-jarvis's at da4a68a5 (SHA-256
  d48f3b4b…0829), the copy clio-relay 2.0.0a101 checks served descriptors
  against, so a descriptor relay passes on with a `geometry` list (surface
  files such as a body's STL, each with an optional label and `visible`) is one
  `open_view` documents and takes: each surface opens beside the data as its own
  scene object, hidden when `visible` is false, and one ParaView cannot read is
  named in the dataset's note. The schema's bytes are now checked against that
  SHA-256 when loaded. A live view whose connector is cleared or pointed
  elsewhere now ends with that reason instead of staying on "Reconnecting", and
  it keeps checking after a status call fails. The node folder is keyed by
  version, so ParaView machines prepare a new one on first use.

- **MCP servers start with one OpenBLAS thread**: `clio-kit mcp-server` sets
  `OPENBLAS_NUM_THREADS=1` for the server unless you set it yourself. OpenBLAS
  commits 32 MB per worker thread when numpy loads, one per extra logical CPU,
  so a numpy server on a 12-CPU machine committed about 430 MB before its first
  call; it now commits about 70 MB. Set the variable to restore threaded BLAS.

- **paraview, no BP5-specific follow**: the node no longer parses a growing
  ADIOS2 BP5 folder's index and metadata to read only whole steps, no longer
  keeps BP5 readers open through a rollback, and `watch_steps` no longer ends
  as `finished` from the BP index's writer flag. A growing folder or file
  series is followed as any source is: re-read when what is on disk changes,
  with a pattern's files read once they have settled. Reading a finished BP
  output is unchanged.

- **jarvis: three pipeline tools now ask before they run**: `load_pipeline`,
  `export_pipeline` and `get_pkg_config` no longer carry `readOnlyHint`.
  Loading a pipeline imports each step's package and runs its constructor and
  hooks, so clients that auto-approve read-only tools now ask first. The user
  contract (`jarvis-user-v3.7.2`) is unchanged.
- **clio-core-skills, a new skill collection for CLIO Core**: `storage-compose`
  chooses and orders the shipped modules into a `compose` section and states
  what an acknowledged put means, when data is durable and what each failure
  loses; `chimod-dev` writes and extends ChiMods and data-path operators;
  `gpu-vector` writes and tunes kernels over the paged out-of-core vector.
  One skill per shipped module documents every compose key, its client API
  and what it loses per failure, for users without the CLIO Core source:
  `clio-runtime-config`, `clio-bdev`, `clio-cte-core`, `clio-cte-caches`,
  `clio-replication`, `clio-compressor`, `clio-indexer`, `clio-fs` and
  `clio-cae`.
  Install with `clio-kit skill install --bundle clio-core` or
  `claude plugin install clio-core-skills@clio-kit`.
- **paraview 3.3.0, joins a running pvserver**: `PARAVIEW_PVSERVER` names a
  `pvserver` (`host:port`, such as a relay's local port for one running in a
  cluster job) for the node half to join. Datasets, globs and the steps of a
  growing source are then read and checked on the server's machine, so only
  the rendered view crosses. `PARAVIEW_VERSION` pins the ParaView the node
  half must run; when this machine has no `pvpython` of that version, the
  server fetches Kitware's official binaries into clio-kit's cache, checked
  against a pinned SHA-256 (5.13.1 for Windows x86-64). The node half runs
  ParaView 5.13 and Python 3.10 as well as 6.x, and natively on Windows.
- **paraview 3.2.0, a view that follows a growing source**: `open_view` takes
  a `view` descriptor (`clio.view-descriptor.v1`, vendored from clio-jarvis)
  naming the reader, its properties, how to follow and the first display. As
  the source grows (an ADIOS2 BP output still being written, or a series of
  files), the node re-reads the reader's time steps: a view on the latest step
  moves to each new step, and a view set to an earlier step stays there and
  reports how many newer steps exist. `watch_steps` runs as an MCP task and
  reports every new step as task progress, and the view reports each step to
  the agent. `measure_over_time` returns a field's statistics at every step for
  analysis after a run. Colour map names without their qualifier
  ("Viridis (matplotlib)") resolve, a fixed colour range survives later display
  changes, and a free colour range grows with the data while following.
  ParaView machines prepare a new `3.2.0` folder (saved scenes are carried
  over). A host that runs each server in its own sandbox no longer blocks
  ParaView in its other conversations: a node half left by another sandbox,
  which cannot be reached or stopped from outside it, is left alone and the
  front runs its own beside it. Each node half clears the records of node
  halves whose sandbox has gone, so they do not accumulate. `open_view` with
  no path and no running ParaView session opens an empty scene that
  `run_scene_script` fills, instead of failing with `no_dataset`. A growing
  ADIOS2 BP5 output can be opened as soon as its run starts: `open_view` waits
  while the folder changes until a whole step is on disk, and the node reads a
  growing BP5 folder only when its index, metadata and data agree. ParaView's
  reader took the node down on a folder whose index ran ahead of its metadata.
  Scene scripts can name ParaView 5 colour presets ("Viridis (matplotlib)"),
  and `ColorBy(display, None)` on an uncoloured display does nothing.
- **paraview tools declare their behaviour**: every tool sets the read-only,
  destructive and idempotent hints and carries tags, and the server offers an
  `explore_dataset` prompt that opens a dataset, measures it and captures the
  view.

## 2.13.0 - 2026-11-19

- **globe server removed**: the plain 3D globe (the MCP Apps map example,
  `@modelcontextprotocol/server-map`) only framed a named region and could not
  draw points or GeoJSON. Geo's `show_on_globe` replaces it; `clio-geoscience`
  no longer includes `clio-globe`.
- **geo 2.4.0, layers on an interactive globe**: `show_on_globe` takes the
  layers and styles `render_feature_map` takes (GeoJSON inline or as paths,
  `color_by`, `category_colors`, `epa_aqi`, colormaps, legends) and shows them
  on a CesiumJS globe with OpenStreetMap tiles, as an MCP Apps view
  (`ui://geo/globe`). Points are dots, labelled when few; a layer list toggles
  layers and shows legends; clicking a feature lists its properties and
  reports it to the agent as `selected_feature`, and a host that sets
  `selected_feature` (a linked table row) turns the globe to that feature. The
  view offers `fly_to`, `select_feature`, `add_layer`, `remove_layer`,
  `set_style` and `get_view`, follows the host's theme, and is saved under a
  view id so a reopen shows the same layers, re-reading files. The agent reads
  only layer names, counts and bounds; the GeoJSON goes to the view.
- **paraview 3.1.0, ParaView controls in the view**: the live view gains a
  compact left tool rail: a pipeline browser (show, hide, select, remove), an
  Add filter palette (Contour, Slice, Clip, Threshold, Glyph, Stream Tracer,
  Calculator) with a short property form, display controls (representation,
  colour by field and component, colour map, rescale, legend, opacity), camera
  presets (reset, look along each axis, parallel projection), data
  information, and play and step controls for time. Every control runs the
  same command as the agent's tools, and the view reports what the person
  changed to the agent. `set_representation` takes `component`, `scalar_bar`
  and `rescale`; `set_camera` takes `direction` and `parallel_projection`;
  `scene_state` lists recent changes and who made them. The view follows the
  host's light or dark theme and style variables. The node folder adds
  trame-vuetify 3.3.0, so ParaView machines prepare a new `3.1.0` folder
  (saved scenes are carried over). Colour maps are saved with the scene and
  restored exactly on reopen, and no longer leak from one scene to the next.
- **paraview 3.0.0, rebuilt**: the ParaView server is a new server. A plain
  Python front speaks MCP and lists its tools with no ParaView installed; a
  node half runs in ParaView's own Python on this machine or on another one
  reached with one system `ssh` (your keys and config, a jump host, one
  forwarded port; a host that wants a password fails at once with a clear
  message). `open_view` shows the data in a live trame view (an MCP Apps view
  that rotates in the browser and switches to server rendering for large
  geometry); thirteen scene tools change, measure, capture and export the
  scene, each committing whole or rolling back, and the scene is saved and
  restored by id. The 26 tools of 2.2.7, `--multi-clients` and `viz.html` are
  gone. The `clio-analysis` bundle is 1.1.0.

## 2.12.7 - 2026-11-13

Every MCP server ships a patch release with opentelemetry-api 1.45.2, which
fixes a denial of service (CVE-2026-126360). adios 2.3.2 and paraview 2.2.8
also install adios2 from wheels on macOS, hdf5 2.3.1 keeps its metrics inside
the cache directory it was granted, and every Python server runs on Python
3.12. 2.12.6 was tagged but never published; 2.12.7 is the first release that
carries these changes.

- **opentelemetry-api security fix**: every server lock, the launcher's lock
  and clio-agentic-search's lock move to opentelemetry-api 1.45.2, which fixes
  quadratic-time `traceparent` parsing (CVE-2026-126360, GHSA-mf5v-w3w3-f6cg).
  Every server takes a patch version and is republished to the MCP Registry.
- **adios2 wheels on macOS**: adios and paraview now require adios2
  2.13.0.1001 or later, the first release with macOS wheels, so their first
  prepare on a Mac no longer compiles adios2 from source. Both servers are
  relocked; Windows still skips adios2 (#417).
- **hdf5 writes only where it is allowed**: hdf5 no longer creates
  `~/.hdf5_mcp` when it is imported. Metrics are saved under the server's
  granted cache directory, which is created only when metrics are first
  written (#418).
- **Python 3.12 for every Python server**: each Python server carries a
  `.python-version` of 3.12, so uv never picks a newer interpreter for which
  some dependencies have no wheels and must build from source (#419).
- **Windows can build clio-kit from source**: the wheel build hook reads
  component sources as UTF-8 instead of the locale encoding, which failed with
  a cp1252 `UnicodeDecodeError` on Windows (#421).

## 2.12.6 - 2026-11-13

Tagged but not published: its release checks failed on a new opentelemetry-api
advisory (CVE-2026-126360). Its changes ship in 2.12.7.

## 2.12.5 - 2026-11-13

adios 2.3.1 no longer builds adios2 from source on Windows. Every other MCP
server keeps the version it already published. 2.12.4 was tagged but never
published; 2.12.5 is the first release that carries this change.

- **adios starts in seconds on Windows**: adios2 publishes no Windows wheels,
  so uv compiled it from the sdist on the server's first prepare (457 s on a
  cold cache with MSVC present, a failure without one), and the result never
  imported. The adios2 dependency is now marked `sys_platform != 'win32'`; on
  a new Windows install the first prepare drops to about 16 s. The server and
  `list_bp5` keep working on Windows; the tools that read BP5 contents raise a
  typed `Adios2Unavailable` (reason `adios2_unavailable`) that says "ADIOS2
  bindings aren't available on Windows" instead of a raw import error (#413).

## 2.12.4 - 2026-11-13

Tagged but not published: its release checks failed because the adios server
still reported version 2.3.0. Its changes ship in 2.12.5.

## 2.12.3 - 2026-11-11

Launcher fixes, ndp 2.2.8 works against the public NDP catalog, and the web
server works behind a SOCKS proxy. Every other MCP server keeps its 2.12.0
version. 2.12.1 and 2.12.2 were tagged but never published; 2.12.3 is the
first release that carries these changes.

- **Self-healing server environments**: a Python server environment left
  half-built by an interrupted or denied first build (no `pyvenv.cfg` or
  interpreter) is set aside and rebuilt on the next launch instead of failing
  every later start with "not a valid Python environment". A missing
  environment is created in a temporary sibling directory and renamed into
  place, and concurrent launches of the same server wait on a per-environment
  build lock (#403).
- **`clio-kit mcp-server --prepare <server>`** builds or syncs a server's
  environment without starting it, prints one `clio-kit.mcp-prepare.v1` JSON
  result line, and exits with a typed code: 1 unknown server, 10 build failed,
  11 access denied, 12 path too long, 13 network, 14 uv missing. It is safe to
  repeat (#402).
- **ndp 2.2.8 defaults to the public NDP catalog**: with no configuration the
  server now queries the NDP CKAN catalog at
  `https://nationaldataplatform.org/catalog` (override with `NDP_CATALOG_URL`)
  instead of a retired endpoint that no longer answers. Setting `NDP_API_URL`
  still selects a self-hosted NDP Endpoint API, which is required for the
  `local` and `pre_ckan` catalogs. Connection errors name the URL and the
  variable that controls it, and the `ndp://catalogs` resource reports the
  active backend (#401).
- **web works behind a SOCKS proxy**: the web server now depends on
  `httpx[socks]`, so a sandboxed Windows launch that sets
  `ALL_PROXY=socks5h://...` no longer fails with "Using SOCKS proxy, but the
  'socksio' package is not installed" (#407).

## 2.12.2 - 2026-11-11

Tagged but not published: main moved past the tag before its build ran.
Its changes ship in 2.12.3.

## 2.12.1 - 2026-11-11

Tagged but not published: its release checks failed on a stale README
version row. Its changes ship in 2.12.2.

## 2.12.0 - 2026-11-08

Five servers gain tool behavior found by running them through a coding agent
on planted scientific datasets. Every other server takes a patch release for the
joserfc 1.7.7 and pyasn1 0.6.5 lock updates (#398).

- **adios 2.3.0**: new `variable_stats` gives per-step min, max, mean and std
  with the index of each extreme in one call. `read_variable_at_step` reads
  `start`/`count` slices and refuses reads above `max_elements` (default
  10000) with a hint instead of returning 55k values. `list_bp5` defaults to
  the working directory, single string attributes come back as strings, and
  the instructions name the real tools.
- **hdf5 2.3.0**: `hdf5_aggregate_stats` takes `axis` for per-index profiles,
  `visit` returns shape, dtype, chunks, compression and attributes per node
  from an optional group path, `get_chunks` reports compression, and
  `read_partial_dataset` accepts list or bracketed `start`/`count`.
  `open_file` and `close_file` are annotated read-only.
- **pandas 2.4.0**: new read-only `aggregate` returns grouped results inline
  without writing a file, with `column:month` style date buckets, duplicate
  removal, a query filter and several operations per column. `profile_data`
  reports IQR outlier counts and the rows furthest from the median, and each
  `validate_data` violation lists up to 10 offending rows. Tools that write
  side files are annotated destructive.
- **parquet 2.3.0**: `aggregate_column` takes `group_by` and comma-separated
  operations and reads only the needed columns; `summarize` reports per-column
  null counts. Local-file tools declare `openWorldHint: false`.
- **slurm 3.1.0** (contract `clio-kit-slurm-user-v3.1`; v3 stays available):
  the default partition is flagged and node counts are reported, existing
  jobs report the scheduler's reason instead of "Job not found", an invalid
  partition error lists the valid ones, and array jobs no longer write banner
  lines into user stdout.
- **web 2.1.5**: `fetch`, `fetch_events` and `search` declare `openWorldHint`.
- Patch releases for the lock updates: arxiv 2.2.7, chronolog 2.0.5,
  compression 2.2.7, darshan 2.2.7, geo 2.3.3, jarvis 3.7.6, lmod 3.0.3,
  ndp 2.2.7, node-hardware 2.3.2, parallel-sort 2.3.2, paraview 2.2.7,
  plot 2.2.7, scientific-catalog 1.1.6, seismology 2.3.3, spack 2.3.3,
  terrain 2.2.7.

The clio-agentic-search CI jobs and documentation removed in #389 are restored,
and `clio-converter/` and `handoffs/` are no longer tracked.

## 2.11.1 - 2026-10-28

Update audited runtime dependencies for the launcher verification environment
and maintained MCP servers, including patched FastMCP and OpenTelemetry API.
Each affected server receives a new immutable patch version. Tool schemas and
the selective-installation layout remain the ones published in 2.11.0.

## 2.11.0

CLIO Kit now provides a meta-marketplace with 22 MCP servers, six workflow
bundles, 60 portable Agent Skills (20 workflow skills, the dataset-report
skill and 39 adapted coding skills), and two Claude Code agent definitions.
External authors can validate and submit plugin entries; indexed marketplace
collections compile into a versioned catalogue with recorded provenance.
Node/TypeScript and Go projects can use the locked local-project launcher.
The shipped scientific servers remain Python projects.

The CLI can install portable skill folders into an agent's discovery directory.
Native dependency bundles and agent manifests currently target Claude Code;
other clients configure skills and stdio MCP separately. See `setup.md` and the
website's marketplace documentation for tested paths and backend prerequisites.

Scientific fixes make Pandas interpolation, directional fills and categorical
mode fills honor the requested method and report actual fill counts. HDF5
labels sampled statistics with coverage and omits misleading combined totals.
Parallel-sort recognizes bracketed log levels consistently. Slurm diagnostics
use stderr so job submission cannot corrupt the MCP stdout stream.

This release incorporates main's JARVIS 1.8.1 dependency and Web task-based
fetch support, with ordinary-call compatibility for agents without the tasks
extension. All 22 server locks update vulnerable HTTP dependencies, and
fresh registry versions point to the 2.11.0 wheel. The compatible JARVIS user
schema remains v3.7.2; its component release is 3.7.4.

All 22 servers now use stable FastMCP 4.0.3 with MCP Python SDK 2.2.0.
The verification client negotiates the 2026-07-28 protocol and supports legacy
connections. HDF5 exports accept an explicit `export_format` so clients can
select CSV, JSON or NumPy without a mid-call prompt; modern connections default
to JSON. Legacy elicitation remains available when the argument is omitted.

Website builds now use a committed npm lock, updated Docusaurus dependencies
and a pre-build image-format check, documented in `website/README.md`.

### Removed and renamed

The standalone `clio-kit search` command is no longer part of this package.
The `geojson` server merged into `geo`, and `sac` and `seismic` merged into
`seismology`; tool names are unchanged, and launching a retired name prints
where it went. The launcher now lists 22 servers.

## 2.10.5

### Python 3.13: pandas and plot servers install again

The pandas and plot MCP servers declared stale numpy-2.0-transition
ceilings (`numpy<2`) that are unsatisfiable on Python 3.13-only hosts --
numpy 1.x ships no 3.13 wheels, so those servers could never install there
(found live on a university cluster). The ceilings are gone and every
related floor is re-anchored to the first numpy-2-compatible releases
(pandas >= 2.2.2, matplotlib >= 3.8.4, scipy >= 1.13, PyTables >= 3.10.1),
and -- the part that actually reaches your machine -- the BUNDLED lockfiles
both servers install from were regenerated, so `uv run --frozen` now
resolves real wheels on Python 3.10 through 3.13. Python 3.13 joined the CI
matrix so this class cannot ship again. The pandas server also no longer
drags pytest in as a runtime dependency.
## 2.10.3

### Interceptors: instrument an application with Darshan through JARVIS

A JARVIS pipeline can now bind an interceptor package (such as the Darshan
I/O profiler) to a target application using jarvis-cd's own directional
`interceptors` mechanism: the target names its interceptor, recognition is
by package type rather than name or position, and the interceptor's
environment injection follows jarvis-cd's real lifecycle. This also fixes a
real ordering defect — the kit previously called `configure()` eagerly,
while jarvis-cd's lifecycle only calls `modify_env()`, so interceptor
environments never reached the launched processes.

### JARVIS user contract advances to v3.7.2

The interceptor target-binding surface is a contract change, so the JARVIS
user contract advances from v3.7.1 to v3.7.2. Relays that verify contract
identity by exact digest must learn the v3.7.2 digest **before** this kit is
deployed to a registered cluster, or the JARVIS registration will be
refused.

## 2.10.2

### JARVIS execution outputs are now fetchable artifacts

When a JARVIS pipeline execution finishes, the files it produced directly in
its execution directory (stdout/stderr logs, dumps, checkpoints, and other
generated output) are now automatically declared as artifacts on that
execution. Previously these files existed on disk but were invisible to
`jarvis_get_execution` unless a package explicitly registered them; now they
show up in the same bounded, paged artifact listing as everything else, typed
by role (`log`, `frame`, `output`, ...) and capped so a runaway output
directory can't blow out a response. Combined with the existing bounded
inline content read (`content_max_bytes`), this means a failed run's own
`stdout.log`/`stderr.log`/simulation log is directly readable through
`jarvis_get_execution` without a separate file-access tool.

### JARVIS user contract advances to v3.7.1

The wire contract for the JARVIS user tool surface (`clio-kit-jarvis-user`)
advances from v3.7 to v3.7.1, an additive patch revision: the artifact `role`
enum gains `frame` (for scientific output files like `.h5`, `.dcd`, `.vtk`,
trajectory/checkpoint frames) alongside the execution-output declarations
above. No tool is renamed, removed, or gains a required field. Every prior
contract revision (down to `clio-kit-jarvis-user-v3`) remains loadable by
exact identifier — nothing already deployed is invalidated by this bump.

This release also closes a gap where a kit build could be asked to load the
`clio-kit-jarvis-user-v3.7` contract family and not recognize it. The kit now
fully recognizes and ships v3.7 (historical) and v3.7.1 (current).

## 2.10.1 and earlier

See [GitHub Releases](https://github.com/iowarp/clio-kit/releases) for notes
on prior versions.
