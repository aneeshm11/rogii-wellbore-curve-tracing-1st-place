import json, sys, re, html
from kagglesdk import KaggleClient
from kagglesdk.discussions.types.discussions_api_service import ApiGetTopicRequest, ApiListCommentsRequest
c = json.load(open("/workspace/kaggle.json"))
OUT = "/workspace/scratch/forensics/forum"


def clean(s):
    s = re.sub(r"<[^>]+>", " ", s or ""); return re.sub(r"[ \t]+", " ", html.unescape(s)).strip()


def show(cm, depth=0):
    print("  " * depth + f"- [{str(cm.post_date)[:16]}] {cm.author_name} (v{cm.votes}): {clean(cm.content)}")
    for r in (cm.replies or []):
        show(r, depth + 1)


with KaggleClient(username=c["username"], password=c["key"]) as k:
    api = k.discussions.discussion_api_client
    for tid in [int(x) for x in sys.argv[1:]]:
        r = ApiGetTopicRequest(); r.id = tid
        try:
            t = api.get_topic(r).topic
        except Exception as e:
            print(tid, "ERR", repr(e)[:200]); continue
        print("=" * 110); print(f"TOPIC {t.id} | {t.title} | by {t.author_name} | posted {str(t.post_date)[:16]} | votes {t.votes} | comments {t.comment_count} | forum {t.forum_name} | {t.url}")
        print(clean(t.content)); print("-" * 60)
        tok = None
        for page in range(10):
            q = ApiListCommentsRequest(); q.topic_id = tid; q.page_size = 100
            if tok:
                q.page_token = tok
            try:
                resp = api.list_comments(q)
            except Exception as e:
                print("comments ERR", repr(e)[:200]); break
            for cm in (resp.comments or []):
                show(cm)
            tok = resp.next_page_token
            if not tok:
                break
