def select_group(input_fn=input, *, head_front=False):
    options = {'1': 'front', '2': 'rear'}
    menu = '\n相机标定\n  1. 前向：底盘前双目 + 头部前双目\n  2. 后向：底盘后双目 + 头部后双目'
    if head_front:
        options['3'] = 'head-front'
        menu += '\n  3. 头部前双目采集（逐组拍摄）'
    choices = '/'.join((*options, 'q'))
    print(menu + '\n  q. 退出', flush=True)
    while True:
        try:
            choice = input_fn(f'请选择 [{choices}]：').strip().lower()
        except EOFError:
            raise SystemExit('请在终端运行 run.sh 并选择相机组') from None
        if choice in options:
            return options[choice]
        if choice in ('q', '退出'):
            return None
        print(f'请输入 {choices} 中的选项。', flush=True)
