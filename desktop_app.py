import os
import sys
from pathlib import Path


def main():
    from research_agent.desktop import launch
    return launch()


if __name__ == "__main__":
    try:
        if "--self-test" in sys.argv:
            from research_agent.selftest import run_selftest
            output = sys.argv[sys.argv.index("--self-test")+1]
            run_selftest(output)
        else:
            sys.exit(main())
    except Exception:
        import traceback
        if "--self-test" in sys.argv:
            target = Path(sys.argv[sys.argv.index("--self-test")+1])
            target.mkdir(parents=True, exist_ok=True)
            (target/"selftest-error.log").write_text(traceback.format_exc(), encoding="utf-8")
            sys.exit(1)
        from research_agent.workspace import user_data_dir
        path = user_data_dir()/"startup-error.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(traceback.format_exc(), encoding="utf-8")
        if getattr(sys, "frozen", False):
            import ctypes
            from research_agent import APP_NAME
            ctypes.windll.user32.MessageBoxW(0, f"程序未能启动，错误记录：{path}", APP_NAME, 0)
        else:
            raise
