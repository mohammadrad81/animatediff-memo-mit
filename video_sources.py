"""The three video datasets of the fine-tuning (README section 10): WebVid-10M, OpenVid-1k and UCF-101.

A video is named by its `videoid` everywhere (tables, prompt sheets, generated GIFs <videoid>.gif):
  WebVid-10M    its number, e.g. 1057849933
  OpenVid-1k    openvid_<key of the OpenVid archive>, e.g. openvid_zhaXM3bf0Io_9_0to165
  UCF-101       ucf101_<file name without .avi>, e.g. ucf101_v_ApplyEyeMakeup_g08_c01
so the source of a video can always be read from its name (source_of), and clip_file finds its file.
"""
import os
import re

from webvid import video_path

SOURCES = ["webvid", "openvid", "ucf101"]
SOURCE_NAMES = {"webvid": "WebVid-10M", "openvid": "OpenVid-1k", "ucf101": "UCF-101"}
PREFIX = {"openvid": "openvid_", "ucf101": "ucf101_"}

# UCF-101's five action types, with its 101 classes as named by their folders in UCF101.rar. The assignment is that
# of the UCF-101 paper (Soomro et al., 2012): Fig. 5 lists the classes in this order, "1-50: Sports, 51-60: Playing
# Musical Instrument, 61-80: Human-Object Interaction, 81-96: Body-Motion Only, 97-101: Human-Human Interaction".
UCF_TYPES = {
    "Sports": [
        "Archery", "BalanceBeam", "BaseballPitch", "Basketball", "BasketballDunk", "BenchPress", "Biking", "Billiards",
        "Bowling", "BoxingSpeedBag", "BoxingPunchingBag", "BreastStroke", "CleanAndJerk", "CliffDiving",
        "CricketBowling", "CricketShot", "Diving", "Fencing", "FieldHockeyPenalty", "FrisbeeCatch", "FloorGymnastics",
        "FrontCrawl", "GolfSwing", "HammerThrow", "HighJump", "HorseRace", "JavelinThrow", "IceDancing", "HorseRiding",
        "Kayaking", "LongJump", "ParallelBars", "PoleVault", "PommelHorse", "Punch", "Rafting", "Rowing", "Shotput",
        "Skiing", "Skijet", "SkyDiving", "SoccerPenalty", "StillRings", "SumoWrestling", "Surfing", "TableTennisShot",
        "TennisSwing", "ThrowDiscus", "UnevenBars", "VolleyballSpiking"],
    "Playing Musical Instruments": [
        "Drumming", "PlayingGuitar", "PlayingPiano", "PlayingTabla", "PlayingViolin", "PlayingCello", "PlayingDaf",
        "PlayingDhol", "PlayingFlute", "PlayingSitar"],
    "Human-Object Interaction": [
        "ApplyEyeMakeup", "ApplyLipstick", "BlowDryHair", "BrushingTeeth", "CuttingInKitchen", "Hammering", "HulaHoop",
        "JugglingBalls", "JumpRope", "Knitting", "Mixing", "MoppingFloor", "Nunchucks", "PizzaTossing", "ShavingBeard",
        "SkateBoarding", "SoccerJuggling", "Typing", "WritingOnBoard", "YoYo"],
    "Body-Motion Only": [
        "BabyCrawling", "BlowingCandles", "BodyWeightSquats", "HandstandPushups", "HandstandWalking", "JumpingJack",
        "Lunges", "PullUps", "PushUps", "RockClimbingIndoor", "RopeClimbing", "Swing", "TaiChi", "TrampolineJumping",
        "WalkingWithDog", "WallPushups"],
    "Human-Human Interaction": ["BandMarching", "Haircut", "HeadMassage", "MilitaryParade", "SalsaSpin"],
}
UCF_TYPE_OF = {c: t for t, classes in UCF_TYPES.items() for c in classes}
assert len(UCF_TYPE_OF) == 101
# The class names of the paper where the folder name is shorter (given to the captioning model as a hint).
UCF_NAMES = {"Basketball": "Basketball Shooting", "Billiards": "Billiards Shot", "Mixing": "Mixing Batter",
             "SalsaSpin": "Salsa Spins", "WalkingWithDog": "Walking with a dog", "Nunchucks": "Nunchucks",
             "YoYo": "Yo-yo", "TaiChi": "Tai Chi", "Skijet": "Jet ski"}
# The groups of the test set of UCF-101's official split 1 (testlist01.txt of UCF101TrainTestSplits-RecognitionTask.zip):
# the FVD reference comes from these, the fine-tuning from groups 8-25. All the clips of a group are cut from one
# YouTube video, so a group must never be on both sides.
UCF_TEST_GROUPS = range(1, 8)
# File names have a few spellings that differ from their folder (v_HandStandPushups_... in HandstandPushups/).
_UCF_FOLDER = {c.lower(): c for c in UCF_TYPE_OF}


def ucf_name(folder):
    """'ApplyEyeMakeup' -> 'Apply Eye Makeup' (the paper's name)."""
    return UCF_NAMES.get(folder, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", folder))


def ucf_parts(name):
    """'v_ApplyEyeMakeup_g08_c01' -> (folder 'ApplyEyeMakeup', group 8, clip 1)."""
    m = re.fullmatch(r"v_([A-Za-z]+)_g(\d+)_c(\d+)", name)
    if not m:
        raise ValueError(f"not a UCF-101 clip name: {name}")
    return _UCF_FOLDER[m.group(1).lower()], int(m.group(2)), int(m.group(3))


def openvid_source(key):
    """The YouTube video an OpenVid clip was cut from: clips of one YouTube video (e.g. zhaXM3bf0Io_9_0to165 and
    zhaXM3bf0Io_41_0to172) show the same scene or person. Keys are <11-character YouTube id>_..., with 'celebv_' first
    for the clips that come from CelebV-HQ."""
    return key[7:18] if key.startswith("celebv_") else key[:11]


def source_of(videoid):
    """'webvid', 'openvid' or 'ucf101', from the name of the video."""
    videoid = str(videoid)
    for source, prefix in PREFIX.items():
        if videoid.startswith(prefix):
            return source
    return "webvid"


def clip_file(args, videoid):
    """The video file of any of the three sources. args: --root (WebVid), --openvid-root, --ucf-root."""
    videoid = str(videoid)
    source = source_of(videoid)
    if source == "openvid":
        return os.path.join(args.openvid_root, "videos", videoid[len(PREFIX["openvid"]):] + ".mp4")
    if source == "ucf101":
        name = videoid[len(PREFIX["ucf101"]):]
        return os.path.join(args.ucf_root, "UCF-101", ucf_parts(name)[0], name + ".avi")
    return video_path(args, videoid)


def add_source_args(parser):
    """The folders of OpenVid-1k and UCF-101 (`finetune.py prepare-openvid` / `prepare-ucf101` make them)."""
    parser.add_argument("--openvid-root", default="data/openvid", help="the OpenVid-1k folder of `finetune.py prepare-openvid`")
    parser.add_argument("--ucf-root", default="data/ucf101", help="the UCF-101 folder of `finetune.py prepare-ucf101`")
