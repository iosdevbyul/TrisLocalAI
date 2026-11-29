# macOS deployment

Use a stable checkout location and Python 3.11 or newer. Run
`bash scripts/install-macos.sh` (optionally set PYTHON to a specific interpreter).
The script installs into .venv and prepares a user LaunchAgent in ~/Library/LaunchAgents.
Installation checks Ollama availability and the configured model. It does not
install Ollama, pull models, start inference, or bootstrap the service.

Commands from the checkout:

    .venv/bin/tris-local-ai-service start
    .venv/bin/tris-local-ai-service status
    .venv/bin/tris-local-ai health
    .venv/bin/tris-local-ai status
    .venv/bin/tris-local-ai-service stop
    .venv/bin/tris-local-ai-service uninstall

The start action loads the job into the current GUI login session. RunAtLoad is
enabled and KeepAlive is disabled: macOS may also load the installed plist at
subsequent login, but it will not continuously restart a failed process. To
prevent login startup, stop and uninstall the agent. No inference occurs without
a client request. Restart is stop followed by start after a clean shutdown.
Launchctl may forcibly terminate the job after ExitTimeOut (2400 seconds);
the crash marker then requires operator recovery. Never clear it automatically.

Set TRIS_LOCAL_AI_STATE_DIR consistently during installation and client use.
The installed agent pins that state directory. To change it, stop and uninstall
with the original configuration before reinstalling. Optional config.toml in that state directory is read by the service and CLI clients.
See release-readiness.md.

Logs are in the private state directory under logs/. Journal and logs are
retained on uninstall; journal rotation is automatic, service log rotation is explicit. Do not move the checkout or
delete its virtual environment while the agent is registered. Installation
refuses an existing plist; stop/uninstall first to replace it. A failed install
may leave the virtual environment in place.

Real launchctl behavior, Intel Mac installation and actual Ollama acceptance
must be verified on the target machine; CI only tests plist construction.
