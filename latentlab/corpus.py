"""内置小型训练语料与自定义文本加载。

每次训练都会记录语料的精确 SHA-256、字符数与词表大小，保证实验可复现、可核对。
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

CLASSICAL_CN_BASE = """
春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。
床前明月光，疑是地上霜。举头望明月，低头思故乡。
白日依山尽，黄河入海流。欲穷千里目，更上一层楼。
红豆生南国，春来发几枝。愿君多采撷，此物最相思。
空山不见人，但闻人语响。返景入深林，复照青苔上。
独坐幽篁里，弹琴复长啸。深林人不知，明月来相照。
山中相送罢，日暮掩柴扉。春草明年绿，王孙归不归。
终南阴岭秀，积雪浮云端。林表明霁色，城中增暮寒。
向晚意不适，驱车登古原。夕阳无限好，只是近黄昏。
千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。
松下问童子，言师采药去。只在此山中，云深不知处。
慈母手中线，游子身上衣。临行密密缝，意恐迟迟归。谁言寸草心，报得三春晖。
葡萄美酒夜光杯，欲饮琵琶马上催。醉卧沙场君莫笑，古来征战几人回。
秦时明月汉时关，万里长征人未还。但使龙城飞将在，不教胡马度阴山。
黄河远上白云间，一片孤城万仞山。羌笛何须怨杨柳，春风不度玉门关。
青海长云暗雪山，孤城遥望玉门关。黄沙百战穿金甲，不破楼兰终不还。
月落乌啼霜满天，江枫渔火对愁眠。姑苏城外寒山寺，夜半钟声到客船。
朝辞白帝彩云间，千里江陵一日还。两岸猿声啼不住，轻舟已过万重山。
故人西辞黄鹤楼，烟三月下扬州。孤帆远影碧空尽，唯见长江天际流。
天门中断楚江开，碧水东流至此回。两岸青山相对出，孤帆一片日边来。
日照香炉生紫烟，遥看瀑布挂前川。飞流直下三千尺，疑是银河落九天。
两个黄鹂鸣翠柳，一行白鹭上青天。窗含西岭千秋雪，门泊东吴万里船。
好雨知时节，当春乃发生。随风潜入夜，润物细无声。野径云俱黑，江船火独明。晓看红湿处，花重锦官城。
国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。烽火连三月，家书抵万金。白头搔更短，浑欲不胜簪。
风急天高猿啸哀，渚清沙白鸟飞回。无边落木萧萧下，不尽长江滚滚来。万里悲秋常作客，百年多病独登台。艰难苦恨繁霜鬓，潦倒新停浊酒杯。
岱宗夫如何，齐鲁青未了。造化钟神秀，阴阳割昏晓。荡胸生曾云，决眦入归鸟。会当凌绝顶，一览众山小。
昔人已乘黄鹤去，此地空余黄鹤楼。黄鹤一去不复返，白云千载空悠悠。晴川历历汉阳树，芳草萋萋鹦鹉洲。日暮乡关何处是，烟波江上使人愁。
锦瑟无端五十弦，一弦一柱思华年。庄生晓梦迷蝴蝶，望帝春心托杜鹃。沧海月明珠有泪，蓝田日暖玉生烟。此情可待成追忆，只是当时已惘然。
相见时难别亦难，东风无力百花残。春蚕到死丝方尽，蜡炬成灰泪始干。晓镜但愁云鬓改，夜吟应觉月光寒。蓬山此去无多路，青鸟殷勤为探看。
君不见黄河之水天上来，奔流到海不复回。君不见高堂明镜悲白发，朝如青丝暮成雪。人生得意须尽欢，莫使金樽空对月。天生我材必有用，千金散尽还复来。
明月几时有，把酒问青天。不知天上宫阙，今夕是何年。我欲乘风归去，又恐琼楼玉宇，高处不胜寒。起舞弄清影，何似在人间。转朱阁，低绮户，照无眠。不应有恨，何事长向别时圆。人有悲欢离合，月有阴晴圆缺，此事古难全。但愿人长久，千里共婵娟。
大江东去，浪淘尽，千古风流人物。故垒西边，人道是，三国周郎赤壁。乱石穿空，惊涛拍岸，卷起千堆雪。江山如画，一时多少豪杰。遥想公瑾当年，小乔初嫁了，雄姿英发。羽扇纶巾，谈笑间，樯橹灰飞烟灭。故国神游，多情应笑我，早生华发。人生如梦，一尊还酹江月。
壬戌之秋，七月既望，苏子与客泛舟游于赤壁之下。清风徐来，水波不兴。举酒属客，诵明月之诗，歌窈窕之章。少焉，月出于东山之上，徘徊于斗牛之间。白露横江，水光接天。纵一苇之所如，凌万顷之茫然。浩浩乎如冯虚御风，而不知其所止；飘飘乎如遗世独立，羽化而登仙。
客亦知夫水与月乎？逝者如斯，而未尝往也；盈虚者如彼，而卒莫消长也。盖将自其变者而观之，则天地曾不能以一瞬；自其不变者而观之，则物与我皆无尽也，而又何羡乎！且夫天地之间，物各有主，苟非吾之所有，虽一毫而莫取。惟江上之清风，与山间之明月，耳得之而为声，目遇之而成色，取之无禁，用之不竭，是造物者之无尽藏也，而吾与子之所共适。
北冥有鱼，其名为鲲。鲲之大，不知其几千里也。化而为鸟，其名为鹏。鹏之背，不知其几千里也；怒而飞，其翼若垂天之云。是鸟也，海运则将徙于南冥。南冥者，天池也。
永和九年，岁在癸丑，暮春之初，会于会稽山阴之兰亭，修禊事也。群贤毕至，少长咸集。此地有崇山峻岭，茂林修竹，又有清流激湍，映带左右，引以为流觞曲水，列坐其次。虽无丝竹管弦之盛，一觞一咏，亦足以畅叙幽情。是日也，天朗气清，惠风和畅。仰观宇宙之大，俯察品类之盛，所以游目骋怀，足以极视听之娱，信可乐也。
山不在高，有仙则名。水不在深，有龙则灵。斯是陋室，惟吾德馨。苔痕上阶绿，草色入帘青。谈笑有鸿儒，往来无白丁。可以调素琴，阅金经。无丝竹之乱耳，无案牍之劳形。
水陆草木之花，可爱者甚蕃。晋陶渊明独爱菊。自李唐来，世人甚爱牡丹。予独爱莲之出淤泥而不染，濯清涟而不妖，中通外直，不蔓不枝，香远益清，亭亭净植，可远观而不可亵玩焉。
庆历四年春，滕子京谪守巴陵郡。越明年，政通人和，百废具兴，乃重修岳阳楼，增其旧制，刻唐贤今人诗赋于其上，属予作文以记之。予观夫巴陵胜状，在洞庭一湖。衔远山，吞长江，浩浩汤汤，横无际涯；朝晖夕阴，气象万千。不以物喜，不以己悲；居庙堂之高则忧其民，处江湖之远则忧其君。先天下之忧而忧，后天下之乐而乐。
环滁皆山也。其西南诸峰，林壑尤美，望之蔚然而深秀者，琅琊也。山行六七里，渐闻水声潺潺，而泻出于两峰之间者，酿泉也。峰回路转，有亭翼然临于泉上者，醉翁亭也。醉翁之意不在酒，在乎山水之间也。山水之乐，得之心而寓之酒也。
""".strip()


def _build_classical_corpus() -> str:
    """用固定随机种子组织古诗文段落，形成约 2 万字的训练语料。"""
    paragraphs = [p.strip() for p in CLASSICAL_CN_BASE.splitlines() if p.strip()]
    rng = random.Random(20261128)
    blocks: list[str] = []
    for _ in range(8):
        shuffled = paragraphs[:]
        rng.shuffle(shuffled)
        blocks.extend(shuffled)
    return "\n".join(blocks)


def _build_math_seq_corpus() -> str:
    """确定性算术与等差数列语料，方便观察字符级模型从学格式到学规律的过程。"""
    rng = random.Random(20261128)
    lines: list[str] = []
    for _ in range(900):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        lines.append(f"{a}+{b}={a + b}; {a}-{b}={a - b}")
        start, step = rng.randint(1, 30), rng.randint(2, 9)
        seq = ",".join(str(start + i * step) for i in range(6))
        lines.append(f"seq(+{step}): {seq}")
    return "\n".join(lines)


PRESETS: dict[str, dict[str, str]] = {
    "classical_cn": {
        "name": "古诗文选集（内置）",
        "description": "唐诗宋词与古文名篇段落组合，适合观察中文字符级语言模型的损失下降与生成变化",
    },
    "math_seq": {
        "name": "算术与等差数列（内置）",
        "description": "两位数加减与等差数列文本，格式规整，损失台阶清晰",
    },
}


def _grouped_corpus(dataset_id: str) -> tuple[str, int]:
    """Keep every copy of a work or math problem on only one side of the split."""
    rng = random.Random(20261212)
    if dataset_id == "classical_cn":
        works: list[str] = []
        for line in CLASSICAL_CN_BASE.splitlines():
            # 赤壁赋 spans two paragraphs in the source.
            if line.startswith("客亦知夫水与月乎"):
                works[-1] += "\n" + line
            else:
                works.append(line)
        repeats = 8
    else:
        works = _build_math_seq_corpus().splitlines()
        repeats = 1

    groups = list(dict.fromkeys(works))
    held_out = set(rng.sample(groups, max(1, len(groups) // 10)))

    def expand(validation: bool) -> str:
        part = [work for work in works if (work in held_out) == validation]
        blocks: list[str] = []
        for _ in range(repeats):
            if repeats > 1:
                rng.shuffle(part)
            blocks.extend(part)
        return "\n".join(blocks)

    train = expand(False) + "\n"
    return train + expand(True), len(train)


def load_corpus(dataset_id: str, custom_text: str | None = None, file_path: str | None = None,
                *, data_split: str | None = None) -> dict:
    """Materialize both splits in a single reproducible text, recording their boundary."""
    data_split = data_split or ("grouped_v1" if dataset_id in PRESETS else "legacy_v1")
    if data_split not in {"legacy_v1", "grouped_v1"}:
        raise ValueError("未知语料划分方式")
    split = None
    if dataset_id in PRESETS and data_split == "grouped_v1":
        text, split = _grouped_corpus(dataset_id)
        name = PRESETS[dataset_id]["name"]
    elif dataset_id == "classical_cn":
        text = _build_classical_corpus()
        name = PRESETS["classical_cn"]["name"]
    elif dataset_id == "math_seq":
        text = _build_math_seq_corpus()
        name = PRESETS["math_seq"]["name"]
    elif dataset_id == "custom":
        if data_split != "legacy_v1":
            raise ValueError("自定义文本使用按字符位置划分的训练集和验证集")
        if file_path:
            p = Path(file_path)
            text = p.read_text(encoding="utf-8")
            name = f"本地文本：{p.name}"
        elif custom_text and len(custom_text.strip()) >= 256:
            text = custom_text
            name = "自定义输入文本"
        else:
            raise ValueError("自定义语料至少需要 256 个字符")
    else:
        raise ValueError(f"未知数据集：{dataset_id}")

    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    vocab = sorted(set(text))
    if split is None:
        split = len(text) * 9 // 10
    if min(split, len(text) - split) < 2:
        raise ValueError("语料过短，训练集与验证集各自至少需要两个字符构成预测样本")
    return {
        "id": dataset_id,
        "name": name,
        "text": text,
        "data_split": data_split,
        "train_chars": split,
        "sha256": sha,
        "chars": len(text),
        "vocab_size": len(vocab),
    }
