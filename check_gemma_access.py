"""Check whether the HuggingFace token in the Modal `huggingface` secret can
read the license-gated Gemma repo.

    modal run check_gemma_access.py::check

CPU-only and a few seconds, so it costs effectively nothing. Run it before and
after accepting the license: it reports which HF account the token belongs to
(the license has to be accepted by THAT account, not merely by whoever is
logged into the browser) and whether the gated files are readable.
"""
import modal

APP = modal.App("gemma-access-check")

image = modal.Image.debian_slim().pip_install("huggingface-hub>=0.26.0")

REPO = "google/gemma-3-4b-it"


@APP.function(image=image, secrets=[modal.Secret.from_name("huggingface")], timeout=300)
def check():
    import os
    from huggingface_hub import HfApi
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
           or os.environ.get("HUGGINGFACE_TOKEN"))
    print("env vars present:", sorted(k for k in os.environ if "HF" in k.upper() or "HUGG" in k.upper()))
    if not tok:
        print("NO TOKEN found in the secret. Expected HF_TOKEN (or "
              "HUGGING_FACE_HUB_TOKEN). Fix the Modal secret first.")
        return

    api = HfApi(token=tok)
    try:
        me = api.whoami()
        print("token belongs to HF account: %r  (type=%s)" % (me.get("name"), me.get("type")))
        auth = (me.get("auth") or {}).get("accessToken") or {}
        if auth:
            print("token role: %s" % auth.get("role"))
    except Exception as e:
        print("whoami failed: %r -- the token is probably invalid or revoked" % (e,))
        return

    print("\nchecking gated repo %s ..." % REPO)
    try:
        info = api.model_info(REPO, files_metadata=False)
        print("  repo metadata: OK (gated=%s)" % getattr(info, "gated", "?"))
    except GatedRepoError:
        print("  GATED: this account has NOT accepted the license.")
        print("  -> visit https://huggingface.co/%s while signed in as the" % REPO)
        print("     account named above, accept the Gemma terms, then re-run this.")
        return
    except RepositoryNotFoundError:
        print("  NOT FOUND or not visible to this token.")
        return
    except Exception as e:
        print("  model_info failed: %r" % (e,))
        return

    # metadata can succeed while file download is still blocked, so pull a file
    try:
        p = api.hf_hub_download(REPO, "config.json")
        print("  downloaded config.json -> %s" % p)
        print("\nACCESS OK. Gemma-3-4B can be run.")
    except GatedRepoError:
        print("  metadata readable but FILES are gated: accept the license as the")
        print("  account named above, then re-run this.")
    except Exception as e:
        print("  file download failed: %r" % (e,))
