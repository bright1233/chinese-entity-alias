"""Generate a fictional Chinese entity-alias dataset deterministically.

52 fictional entities (companies / people / organizations & places).
Each entity has 5-7 mentions in different written forms, as they appear
in real documents before knowledge-graph ingestion:
  full     registered/full name          e.g. 深圳澜江智能有限公司
  short    everyday short form           e.g. 澜江智能 / 澜江
  suffix   suffix variant                e.g. 澜江集团 / 澜江有限公司
  typo     homophone / look-alike typo   e.g. 澜姜智能 (jiang homophone)
  pinyin   pinyin or pinyin initials     e.g. LJZN / li jianguo
  title    name + title (people)         e.g. 李建国教授

Deliberately includes confusable DISTINCT entities (华兴智能 vs 华星智能,
李建国 vs 李建军, 澜江大学 vs 澜江学院 ...) so precision is tested, not
just recall. All names are fictional.
"""
import json

from pypinyin import Style, lazy_pinyin

# (core, typo_core, city) -- fictional companies; confusable pairs included
COMPANIES = [
    ("澜江智能", "澜姜智能", "深圳"),
    ("华兴智能", "华兴志能", "北京"),   # confusable with 华星智能
    ("华星智能", "华星志能", "上海"),
    ("明远科技", "明远科枝", "杭州"),   # confusable with 明源科技
    ("明源科技", "明源科枝", "南京"),
    ("星野半导体", "星野半导休", "苏州"),
    ("云杉数据", "云杉数剧", "成都"),
    ("青禾生物", "青禾生勿", "武汉"),
    ("望舒能源", "望舒能原", "西安"),
    ("栖凤物流", "栖凤物留", "广州"),
    ("沧海机器人", "沧海机器入", "天津"),
    ("白鹭航空", "白鹭航工", "厦门"),   # confusable with 白鹭航运 below
    ("白鹭航运", "白鹭航云", "宁波"),
    ("松涛软件", "松涛软键", "长沙"),
    ("锦书传媒", "锦书传煤", "重庆"),
    ("归朴农业", "归朴农叶", "合肥"),
    ("听澜医疗", "听澜医辽", "济南"),
    ("照夜光电", "照夜光店", "福州"),
    ("临渊资本", "临渊资夲", "深圳"),
    ("既白设计", "既白设记", "上海"),
]

# (name, typo_name) -- fictional people; confusable pairs included
PEOPLE = [
    ("李建国", "李建囯"),   # confusable with 李建军
    ("李建军", "李建君"),
    ("王晓明", "王晓名"),   # confusable with 王小明
    ("王小明", "王小名"),
    ("张雪梅", "张雪每"),
    ("刘子豪", "刘子毫"),
    ("陈思远", "陈思源"),   # typo collides in sound with a plausible other name
    ("杨柳青", "杨柳清"),
    ("周文博", "周文搏"),
    ("吴海燕", "吴海艳"),
    ("郑天宇", "郑天雨"),
    ("孙丽华", "孙丽花"),
    ("马俊杰", "马俊桀"),
    ("胡晓东", "胡晓冬"),
    ("郭子睿", "郭子瑞"),
    ("何佳怡", "何佳宜"),
]

# (full, abbrev, typo) -- fictional organizations / places
ORGS = [
    ("澜江大学", "澜大", "澜江太学"),       # confusable with 澜江学院
    ("澜江学院", "澜院", "澜江学远"),
    ("望舒理工大学", "望理工", "望舒理工太学"),
    ("青禾市第一人民医院", "青禾一院", "青禾市第一人民医远"),
    ("沧海市", "沧海", "沧每市"),
    ("栖凤山风景区", "栖凤山", "栖凤山风景欧"),
    ("松涛研究院", "松研院", "松涛研究远"),
    ("锦书出版社", "锦书社", "锦书出版杜"),
    ("归朴县", "归朴", "归朴悬"),
    ("听澜湖", "听澜", "听澜胡"),
    ("照夜塔", "照夜", "照夜搭"),
    ("临渊港", "临渊", "临渊巷"),
    ("既白美术馆", "既白馆", "既白美术管"),
    ("星野天文台", "星野台", "星野天文抬"),
    ("云杉国家森林公园", "云杉公园", "云杉国家森林公远"),
    ("白鹭洲湿地公园", "白鹭洲", "白鹭洲湿地公远"),
]


def initials(text: str) -> str:
    return "".join(p[0] for p in lazy_pinyin(text)).upper()


def full_pinyin(text: str) -> str:
    return " ".join(lazy_pinyin(text))


def build():
    entities = []
    for core, typo, city in COMPANIES:
        mentions = [
            (f"{city}{core}有限公司", "full"),
            (f"{core}有限公司", "full"),
            (core, "short"),
            (core[:2], "short"),
            (f"{core}集团", "suffix"),
            (typo, "typo"),
            (initials(core), "pinyin"),
        ]
        entities.append({"canonical": core, "type": "company", "mentions": mentions})
    for name, typo in PEOPLE:
        mentions = [
            (name, "full"),
            (typo, "typo"),
            (full_pinyin(name), "pinyin"),
            (initials(name), "pinyin"),
            (f"{name}教授", "title"),
            (f"{name}博士", "title"),
        ]
        entities.append({"canonical": name, "type": "person", "mentions": mentions})
    for full, abbrev, typo in ORGS:
        mentions = [
            (full, "full"),
            (abbrev, "short"),
            (typo, "typo"),
            (full_pinyin(full), "pinyin"),
            (initials(full), "pinyin"),
        ]
        entities.append({"canonical": full, "type": "org_place", "mentions": mentions})
    return entities


def main():
    entities = build()
    mentions = []
    for eid, e in enumerate(entities):
        for text, variant in e["mentions"]:
            mentions.append({"text": text, "entity": eid, "variant": variant})
    # sanity: identical mention strings belonging to different entities
    seen = {}
    collisions = []
    for m in mentions:
        if m["text"] in seen and seen[m["text"]] != m["entity"]:
            collisions.append(m["text"])
        seen[m["text"]] = m["entity"]
    data = {"entities": [{"canonical": e["canonical"], "type": e["type"]} for e in entities],
            "mentions": mentions}
    json.dump(data, open("dataset.json", "w"), ensure_ascii=False, indent=1)
    from collections import Counter
    print(len(entities), "entities,", len(mentions), "mentions")
    print("variant counts:", dict(Counter(m["variant"] for m in mentions)))
    print("cross-entity identical strings:", collisions or "none")


if __name__ == "__main__":
    main()
