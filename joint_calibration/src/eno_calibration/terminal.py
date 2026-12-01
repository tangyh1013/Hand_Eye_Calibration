def select_group(input_fn=input):
    print('\n四相机联合标定\n  1. 前向：底盘前双目 + 头部前双目\n  2. 后向：底盘后双目 + 头部后双目\n  q. 退出', flush=True)
    while True:
        try:
            choice = input_fn('请选择 [1/2/q]：').strip().lower()
        except EOFError:
            raise SystemExit('请在终端运行 run.sh 并选择相机组') from None
        if choice in ('1', '2'):
            return 'front' if choice == '1' else 'rear'
        if choice in ('q', '退出'):
            return None
        print('请输入 1、2 或 q。', flush=True)
