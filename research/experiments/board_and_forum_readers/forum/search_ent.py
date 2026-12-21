import json, sys, time
from kagglesdk import KaggleClient
from kagglesdk.search.types.search_api_service import ListEntitiesRequest, ListEntitiesFilters
from kagglesdk.search.types.search_enums import DocumentType, ListSearchContentOrderBy
c = json.load(open("/workspace/kaggle.json"))
OUT = "/workspace/scratch/forensics/forum"
FORUM = "ROGII Wellbore curves recognition"
found = {}
with KaggleClient(username=c["username"], password=c["key"]) as k:
    api = k.search.search_api_client
    for q in sys.argv[1:]:
        for dts in ([DocumentType.TOPIC], [DocumentType.COMMENT]):
            tok = None
            for page in range(4):
                f = ListEntitiesFilters(); f.query = q; f.document_types = dts
                r = ListEntitiesRequest(); r.filters = f; r.page_size = 50; r.canonical_order_by = ListSearchContentOrderBy.LIST_SEARCH_CONTENT_ORDER_BY_DATE_CREATED
                if tok:
                    r.page_token = tok
                resp = None
                for attempt in range(3):
                    try:
                        resp = api.list_entities(r); break
                    except Exception as e:
                        print(q, dts[0].name, "ERR", repr(e)[:160], flush=True); time.sleep(40 if "429" in repr(e) else 4)
                if resp is None:
                    break
                docs = resp.documents or []
                for d in docs:
                    dd = d.discussion_document if hasattr(d, "discussion_document") else None
                    fn = getattr(dd, "forum_name", "") if dd is not None else ""
                    if fn == FORUM or "rogii-2" in str(getattr(d, "url", "")):
                        key = (d.document_type.name, d.id)
                        if key not in found:
                            found[key] = dict(type=d.document_type.name, id=d.id, title=d.title, url=getattr(d, "url", ""), created=str(d.create_time), owner=getattr(getattr(d, "owner_user", None), "display_name", ""),
                                              votes=getattr(d, "votes", None), text=(getattr(dd, "message_stripped", "") or "")[:3000], q=q)
                            print("NEW", d.document_type.name, d.id, str(d.create_time)[:16], "|", d.title[:90], "| via", q, flush=True)
                tok = resp.next_page_token
                print(f"  {q} {dts[0].name} page {page}: {len(docs)} docs", flush=True)
                time.sleep(4)
                if not tok or not docs:
                    break
json.dump(list(found.values()), open(f"{OUT}/search_ent_{int(time.time())}.json", "w"), indent=1)
print("DONE", len(found))
