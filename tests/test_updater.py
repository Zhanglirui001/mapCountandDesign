from unittest.mock import Mock, patch

import pytest

from count_and_design.application import updater


pytestmark = [pytest.mark.unit, pytest.mark.regression]


def _release(tag: str) -> dict:
    return {
        "tag_name": tag,
        "name": tag,
        "description": "",
        "assets": {
            "links": [
                {
                    "name": f"Count-and-Design-{tag}.exe",
                    "url": f"https://gitlab.example/{tag}.exe",
                }
            ]
        },
    }


def _response(releases: list[dict]) -> Mock:
    response = Mock(status_code=200)
    response.json.return_value = releases
    return response


@pytest.mark.parametrize(
    ("channel", "tags", "expected"),
    [
        pytest.param(
            "stable",
            [
                "v20260831.102428-SIT",
                "v20260831.102428",
                "v1.5.2-SIT",
                "release-1.5.3",
                "v1.5",
                "v1.5.1",
            ],
            ["v1.5.1"],
            id="stable",
        ),
        pytest.param(
            "preview",
            [
                "v20260831.102428-SIT",
                "v1.5.1",
                "v20260831.102428",
            ],
            ["v20260831.102428"],
            id="preview",
        ),
    ],
)
def test_release_channel_only_accepts_matching_tags(
    channel: str,
    tags: list[str],
    expected: list[str],
) -> None:
    """每个发布通道只接受属于本通道的标签，分支与测试构建一律不出现。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/updater.py`` 中 ``fetch_all_releases``
    的发布通道路由：stable 通道只列正式版本号（形如 ``v1.5.1``），preview 通道只列
    带时间戳的构建（形如 ``v20260831.102428``）；带 ``-SIT`` 后缀的分支测试构建，
    以及 ``release-1.5.3``、``v1.5`` 这类不符合任一通道命名的标签，在两个用户可见
    通道里都不应出现。依赖方是更新对话框的「可用版本」列表
    （``src/count_and_design/gui/views/update_dialog.py`` 中拉取版本的后台线程）与
    对话框里的 Stable / Preview 通道选择；用例按两个通道参数化。

    **2. 必要性（出错时的后果）**
    筛选一放宽，开启 preview 通道的用户就会被推荐 SIT 或其它测试构建——这些产物
    缺陷尚未收敛，装上去可能在正常业务里出错；stable 通道则会把分支标签（如
    ``release-1.5.3``）或半截版本号（如 ``v1.5``）列为「可选正式版本」，用户点安装
    后运行的并不是正式发布产物，事后也说不清自己装的是哪一版。本仓库确实存在
    ``v20260831.102428-SIT`` 这类 CI 为 SIT 分支打出的标签，说明这是真实输入。
    反过来，过滤过严把合法的 ``v1.5.1`` 或时间戳构建也滤掉，用户会看到空列表，
    误以为更新功能坏了。

    **3. 回归背景**
    回归用例（模块级 ``pytest.mark.regression``）。这条通道路由约定分两段修好：
    ``f7f216d chore: 在CI中为SIT分支打包``（2026-08-27）开始为 SIT 分支打
    ``v<日期>.<时间>-SIT`` 标签（仓库中可见 ``v20260831.102428-SIT`` 等标签），
    在此之前这类标签会被当成 preview 推送给预览通道用户，该提交加入显式排除；
    但同一次改动让 stable 通道退化成「凡不是 preview/SIT 的都算正式版」，
    ``release-1.5.3``、``v1.5`` 等标签因此进入可选正式版本。``210e85c fix:
    添加Special Row负值校验``（2026-09-01）改为按正式版本号格式白名单放行，并在
    同一提交新建 ``tests/test_updater.py``（该文件在该提交中为新增文件）。
    stable 一组特意放入 ``v1.5.2-SIT``、``release-1.5.3``、``v1.5``，锁定的正是
    上述两个缺陷的输入。

    **4. 与其他测试的关系**
    ``tests/test_main_window_controllers.py`` 只覆盖更新控制器在设置关闭时跳过检查
    与失败提示分流（``test_update_controller_skips_disabled_automatic_check``、
    ``test_update_controller_reports_manual_check_error``），不校验通道筛选；
    整改前的 ``tests/test_updater_release_channels.py`` 直调私有通道路由，已删除并把
    覆盖面并入本参数化用例。本用例是通过公开 API 保护通道路由的唯一用例。

    **5. 何时更新或删除**
    - 更新：正式版/预览版标签命名规则变化时（例如改用 ``-rc``/``-beta`` 后缀、
      新增发布通道），同步调整参数化分组与输入标签，并保持「每个通道只收自己的
      标签、非法标签两个通道都不出现」这条断言。
    - 删除：仅当更新器不再区分发布通道、改由服务端下发可用版本标记时。删除前应把
      「用户通道里只能出现本通道的正式产物，分支/测试构建不得出现」这条约定迁移到
      替代的版本列表用例。
    """

    releases = [_release(tag) for tag in tags]

    with (
        patch.object(updater.requests, "get", return_value=_response(releases)),
        patch.object(updater, "_resolve_sizes", side_effect=lambda items, _token: items),
    ):
        result = updater.fetch_all_releases(
            "group/project", token="token", channel=channel
        )

    assert [release.tag_name for release in result] == expected


def test_latest_stable_release_picks_newest_matching_and_skips_sit_tags() -> None:
    """正式版列表里排在最前的那个才是「最新版」，测试构建必须跳过。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/updater.py`` 中 ``fetch_latest_release``
    的选版约定：GitLab 按发布时间倒序返回发布列表，函数要从列表第一个开始找，返回
    第一个通过通道筛选的正式版本，排在更前面的 SIT/分支标签必须略过。依赖方是应用
    启动约 1.5 秒后触发的静默更新检查（``src/count_and_design/main.py`` 启动定时器
    → 主窗口的静默检查 → 更新检查控制器 → ``check_for_update`` → 本函数），以及
    用户手动点「检查更新」的路径。列表里放了两个合法正式版，因此断言真正验证「取
    最新」，而不只是「跳过 SIT」。

    **2. 必要性（出错时的后果）**
    选错版本直接变成用户可见的打扰或漏报：若把最新的 ``v1.6.0`` 误判成更旧的
    ``v1.5.1``，已经升到 ``v1.6.0`` 的用户会继续被提示「有新版本」，甚至在同意更新
    时被降级重装；若把排在前面的 SIT 当成最新版，用户会被提示安装测试构建，或在本
    没有正式新版本时也弹出更新提示。启动检查的全部产出就是「要不要提示更新」，判断
    依据错在哪一条，用户就要承受哪一类后果。

    **3. 回归背景**
    回归用例（模块级 ``pytest.mark.regression``）。与通道路由同一根因：``210e85c
    fix: 添加Special Row负值校验``（2026-09-01）为正式版通道加入标签白名单，并在
    同一提交新建 ``tests/test_updater.py``；此前正式版通道会把任意非预览、非 SIT 的
    标签都当作正式版，可能选中分支构建。SIT 标签的排除来自 ``f7f216d chore:
    在CI中为SIT分支打包``（2026-08-27）。本用例原名为
    ``test_latest_stable_release_skips_branch_specific_tags``，列表里只有一个正式版
    标签，``tests/AUDIT-tests.md`` 第 181 行指出「latest 从未被验证」；整改中补入
    第二个正式版并改名为「picks newest matching」，断言随之从 ``v1.5.1`` 改为
    ``v1.6.0``。

    **4. 与其他测试的关系**
    ``test_release_channel_only_accepts_matching_tags`` 覆盖全量版本列表
    （``fetch_all_releases``，版本对话框的上游），逐项比对「哪些标签被保留」；本用例
    覆盖只取一条的 ``fetch_latest_release``（启动检查的上游），只验证保留项中的先后
    次序。两者的 GitLab 响应替身相同，但断言强度不同：前者比对整个结果集，后者只
    确认选中了最新的那一个。``tests/test_main_window_controllers.py`` 覆盖下游的提示
    分流，不涉及选版。

    **5. 何时更新或删除**
    - 更新：若 GitLab 改为提供 latest 端点，或列表排序语义变化，应改按新的返回语义
      构造输入；若新增通道或允许预发布参与「最新正式版」比较，需补充对应标签与断言。
    - 删除：仅当启动检查不再询问「最新版本」（例如改为服务端直接下发升级包）时。
      删除前应把「必须从允许的正式版本中取最新、跳过测试构建」这条约定迁移到替代的
      选版用例。
    """

    # API 返回顺序按 released_at 倒序（新在前）；列表里放两个合法 stable tag，
    # 才能验证“取第一个匹配项”而不只是验证 SIT 被过滤。
    releases = [
        _release("v20260831.102428-SIT"),
        _release("v1.5.1-SIT"),
        _release("v1.6.0"),
        _release("v1.5.1"),
    ]

    with (
        patch.object(updater.requests, "get", return_value=_response(releases)),
        patch.object(updater, "_resolve_sizes", side_effect=lambda items, _token: items),
    ):
        result = updater.fetch_latest_release(
            "group/project", token="token", channel="stable"
        )

    assert result is not None
    assert result.tag_name == "v1.6.0"


@pytest.mark.parametrize(
    ("current", "latest", "expected"),
    [
        ("1.8.0", "1.1.0", True),
        ("1.1.0", "1.1.1", True),
        ("1.1.1", "1.1.0", False),
        ("1.8.0", "1.8.1", True),
    ],
)
def test_is_newer_version_handles_11x_line_reset(
    current: str, latest: str, expected: bool
) -> None:
    assert updater._is_newer_version(current, latest) is expected


def test_latest_stable_prefers_11_line_over_legacy_18() -> None:
    """When v1.1.0 and v1.8.0 both exist, latest stable is the new 1.1.x line."""
    releases = [
        _release("v1.8.0"),
        _release("v1.1.0"),
    ]

    with (
        patch.object(updater.requests, "get", return_value=_response(releases)),
        patch.object(updater, "_resolve_sizes", side_effect=lambda items, _token: items),
    ):
        result = updater.fetch_latest_release(
            "group/project", token="token", channel="stable"
        )

    assert result is not None
    assert result.tag_name == "v1.1.0"


def test_check_for_update_offers_11x_to_legacy_18_client() -> None:
    releases = [_release("v1.1.0")]

    with (
        patch.object(updater, "_running_version", return_value="1.8.0"),
        patch.object(updater.requests, "get", return_value=_response(releases)),
        patch.object(updater, "_resolve_sizes", side_effect=lambda items, _token: items),
    ):
        result = updater.check_for_update("group/project", token="token")

    assert result.update_available is True
    assert result.latest_release is not None
    assert result.latest_release.tag_name == "v1.1.0"


def test_fetch_all_releases_includes_11x_despite_numeric_min() -> None:
    releases = [_release("v1.1.0"), _release("v1.8.0")]

    with (
        patch.object(updater.requests, "get", return_value=_response(releases)),
        patch.object(updater, "_resolve_sizes", side_effect=lambda items, _token: items),
    ):
        result = updater.fetch_all_releases(
            "group/project", token="token", channel="stable"
        )

    assert {r.tag_name for r in result} == {"v1.1.0", "v1.8.0"}
