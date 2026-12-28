"""What ribtool/server.py does on a PC, inside the browser."""
import concurrent.futures as cf


class Serial:                                            # Python in a browser has no threads: same work, in order
    def __init__(self, *a, **k):
        pass

    def map(self, f, *its):
        return [f(*a) for a in zip(*its)]


cf.ThreadPoolExecutor = Serial
import json, pathlib, shutil


def setup(link):
    from ribengine import homog, job
    if link:
        import gpu
        gpu.LINK, job.SOLVER, homog.SOLVER = link, gpu.Elasticity, gpu.Directional


def orient(request):
    from ribtool import orient
    return json.dumps(orient.score(json.loads(request)))


def run(request):
    from ribtool import check, runner
    folder = pathlib.Path('/job')
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    check.write_job(folder, json.loads(request))
    runner.main(folder)
