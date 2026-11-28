from huggingface_hub import snapshot_download
import sys
for rid in sys.argv[1:]:
    p = snapshot_download(repo_id=rid, repo_type="dataset", local_dir=f"data/{rid.replace('/', '__')}")
    print("done", rid, p, flush=True)
