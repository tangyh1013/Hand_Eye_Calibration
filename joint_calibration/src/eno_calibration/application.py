"""Composition root only: bind the configured backend to the common workflow."""
import argparse
import json
from pathlib import Path
import signal
import time
from .terminal import select_group
from .workflow import Session, TERMINAL
from .jobs import SolverProcess
from .paths import output_root


def create_session(root, group, *, mode='simulation', output=None, sessions=None, front_intrinsics=None):
    root = Path(root)
    config = json.loads((root/'configs/web.json').read_text())
    plan = json.loads((root/'configs'/group/'plan.json').read_text())
    if mode == 'simulation':
        from .adapters.simulation.backend import SimulationBackend
        backend = SimulationBackend(root/'assets/simulation', group, config, plan, front_intrinsics=front_intrinsics)
    elif mode == 'hardware':
        from .adapters.sdkpy.backend import HardwareBackend
        backend = HardwareBackend(root, group, config, plan)
    else:
        raise ValueError('Unknown capture backend')
    start_station = plan[0]['station'] if mode == 'hardware' and backend.spec.alignment_before_capture else None
    return Session(backend, SolverProcess(), config,
                   root=sessions or output_root()/'sessions', output=output or output_root()/'config',
                   start_station=start_station)


def run_batch(session):
    """The same ready/start/cancel/fit/export path as HTTP. Explicit batch invocation."""
    def stop(*_):
        session.cancel()
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    started = False
    last_progress = None
    deadline = time.monotonic()+120
    try:
        session.start_preview()
        while True:
            state = session.snapshot()
            progress=(state['state'],state.get('captured',0),state.get('motion_phase'))
            if progress != last_progress:
                print(json.dumps(dict(state=progress[0],captured=progress[1],
                    phase=progress[2],ready=state['ready'],session=str(session.directory)),
                    ensure_ascii=False),flush=True)
                last_progress=progress
            if state['state'] in TERMINAL:
                if state['state'] != 'complete':
                    raise RuntimeError(state['error'] or state['state'])
                return state
            if state['state'] == 'review':
                session.save_result()
            if not started and state['ready']:
                session.request_start()
                started = True
            if not started and time.monotonic() > deadline:
                raise TimeoutError('Preview did not become ready in 120 seconds')
            time.sleep(.1)
    finally:
        try:
            session.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main(root, mode='simulation'):
    parser = argparse.ArgumentParser(description='相机标定与采集')
    groups = ['front', 'rear', 'head-front'] if mode == 'hardware' else ['front', 'rear']
    parser.add_argument('--group', choices=groups)
    if mode == 'hardware':
        parser.add_argument('--auto-capture', action='store_true', help='head-front 单站位腰部轨迹自动采集')
    parser.add_argument('--batch', action='store_true', help='Explicit unattended simulation validation')
    parser.add_argument('--check', action='store_true', help='Read-only deployment preflight; does not open cameras')
    parser.add_argument('--render-only', action='store_true', help='Simulation only: full-plan MuJoCo optical regression, no dynamics')
    if mode == 'simulation':
        parser.add_argument('--front-intrinsics', type=Path, help='factory_intrinsics.json from a front four-camera capture')
    parser.add_argument('--session-root',type=Path,help='Runtime records directory outside the Git checkout')
    parser.add_argument('--web-host')
    parser.add_argument('--web-port',type=int)
    args = parser.parse_args()
    group = args.group or select_group(head_front=mode == 'hardware')
    if group is None:
        return
    auto = getattr(args, 'auto_capture', False)
    if auto and group != 'head-front':
        parser.error('--auto-capture 仅用于 --group head-front')
    if group == 'head-front':
        if args.batch or args.render_only:
            parser.error('头部前双目使用网页逐组采集')
        from .adapters.sdkpy.head_front_capture import run
        try:
            return run(root, check=args.check, sessions=args.session_root, host=args.web_host, port=args.web_port, auto=auto)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(f'头部前双目启动失败（{exc}）') from exc
    if mode == 'hardware':
        if args.render_only:raise ValueError('--render-only is for simulation')
        from .adapters.sdkpy.preflight import inspect
        report = inspect(root, group)
        print(json.dumps(report,ensure_ascii=False,indent=2), flush=True)
        if args.check:
            return report
        if args.batch:
            raise ValueError('Hardware batch motion is not commissioned')
        if report['calibration_ready']:
            from .adapters.web.server import serve
            session=create_session(root,group,mode='hardware',sessions=args.session_root)
            serve(session,session.config,host=args.web_host,port=args.web_port)
            return
        if report['preview_ready']:
            from .adapters.sdkpy.preview_server import serve
            serve(root,group,host=args.web_host,port=args.web_port,sessions=args.session_root)
            return
        raise SystemExit('真机相机预览前置条件未满足，详情见上方检查结果。没有连接控制器或发送运动命令。')
    if args.render_only:
        from .adapters.simulation.verify import run
        return run(root,group,front_intrinsics=args.front_intrinsics)
    session = create_session(root, group,sessions=args.session_root,front_intrinsics=args.front_intrinsics)
    if args.check:
        print(json.dumps(dict(group=group,cameras=session.names,total=session.spec.total,mode=mode)))
        return
    if args.batch:
        print(json.dumps(run_batch(session),ensure_ascii=False))
    else:
        from .adapters.web.server import serve
        serve(session,session.config,host=args.web_host,port=args.web_port)
