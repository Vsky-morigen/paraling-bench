"""One suite entry point, preserving the existing expression CLI."""
import argparse
import json
import sys
from pathlib import Path
from .data import read_bank, save, load
from .runner import run, score_run


def main() -> None:
    args=sys.argv[1:]
    if args and args[0]=='expression':
        from paraling_bench.cli import main as expression
        sys.argv=[sys.argv[0],*args[1:]]
        expression()
        return
    parser=argparse.ArgumentParser(description='主语言 / 副语言理解 / 副语言表达；分别报告成绩')
    modules=parser.add_subparsers(dest='module',required=True)
    modules.add_parser('list')
    modules.add_parser('understanding',help='尚未实现，不产生分数')
    main_parser=modules.add_parser('main-language')
    actions=main_parser.add_subparsers(dest='action',required=True)
    prepare=actions.add_parser('prepare')
    prepare.add_argument('--workbook',type=Path,required=True)
    prepare.add_argument('--output',type=Path,required=True)
    validate=actions.add_parser('validate'); validate.add_argument('--dataset',type=Path,required=True)
    execute=actions.add_parser('run')
    for name in ('dataset','config','output'):
        execute.add_argument('--'+name,type=Path,required=True)
    execute.add_argument('--ids'); execute.add_argument('--resume',action='store_true')
    score=actions.add_parser('score')
    for name in ('dataset','run','output'):
        score.add_argument('--'+name,type=Path,required=True)
    score.add_argument('--reviews',type=Path)
    for action in ('judge','evaluate'):
        auto=actions.add_parser(action)
        for name in ('dataset','config','output'):
            auto.add_argument('--'+name,type=Path,required=True)
        if action=='judge':
            auto.add_argument('--run',type=Path,required=True)
            auto.add_argument('--resume',action='store_true')
        else:
            auto.add_argument('--ids')
    parsed=parser.parse_args(args)
    if parsed.module=='list':
        print('main-language: 主语言（读法双路转写、工具调用、四选一问答）\nexpression: 副语言表达（原有评测）\nunderstanding: 副语言理解（尚未实现）')
    elif parsed.module=='understanding':
        parser.error('副语言理解尚未定义数据和评分，不运行评测')
    elif parsed.action=='prepare':
        from .prepare import prepare
        prepare(parsed.workbook,parsed.output)
    elif parsed.action=='validate':
        items=read_bank(parsed.dataset)
        print(json.dumps({m:sum(i['module']==m for i in items) for m in sorted({i['module'] for i in items})},ensure_ascii=False))
    elif parsed.action=='run':
        run(parsed.dataset,parsed.config,parsed.output,parsed.ids,parsed.resume)
    elif parsed.action in ('judge','evaluate'):
        from .judging import judge_run
        if parsed.action=='evaluate':
            config=load(parsed.config)
            from .judging import validate_config
            validate_config(config)
            parsed.output.mkdir(parents=True,exist_ok=False)
            run_dir=parsed.output/'predictions'
            run(parsed.dataset,parsed.config,run_dir,parsed.ids,False)
            judge_run(parsed.dataset,run_dir,parsed.config,parsed.output/'judging')
        else:
            judge_run(parsed.dataset,parsed.run,parsed.config,parsed.output,parsed.resume)
    else:
        print(json.dumps(score_run(parsed.dataset,parsed.run,parsed.output,parsed.reviews),ensure_ascii=False))


if __name__=='__main__':
    main()
