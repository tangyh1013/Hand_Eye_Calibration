"""Demo-owned manual composition, using the existing SDK task/runtime lifecycle."""
import json
from pathlib import Path
import signal
from eno_sdkpy.hardware import arguments, prepare, run
from eno_sdkpy.application import SdkApplication


def main():
    root=Path(__file__).resolve().parents[4]
    args=arguments(root/'configs/manual_app.yaml')
    application=None
    def stop(*_):raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    try:
        prepare(args)
        if not args.prepare_only:
            from .preflight import require_telemetry
            require_telemetry()
            import stark_telemetry as telemetry
            telemetry.configure_default(Path(telemetry.__file__).with_name('telemetry.toml'),
                                        output_parent=args.output/'telemetry')
            application=SdkApplication(args,simulation=False)
            run(args,application)
    finally:
        # A receipt is affirmative only after the existing lifecycle fully closed.
        lifecycle=args.output/'service_lifecycle.json'
        closed=application is None
        if lifecycle.is_file():
            state=json.loads(lifecycle.read_text())
            closed=not state['cleanup_errors'] and all(s.get('phase') in ('closed','new') for s in state['services'].values())
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'shutdown.json').write_text(json.dumps(dict(closed=closed)))

if __name__=='__main__':main()
