"""Tests for the Discord server introspection and management tool."""

import json
from pathlib import Path
import urllib.error
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest

from tools.discord_tool import (
    DiscordAPIError,
    _ACTIONS,
    _ADMIN_ACTIONS,
    _CORE_ACTIONS,
    _available_actions,
    _fetch_capabilities,
    _discord_request,
    _get_bot_token,
    _load_allowed_actions_config,
    _reset_capability_cache,
    check_discord_tool_requirements,
    discord_admin_handler,
    discord_core,
    get_dynamic_schema_admin,
    get_dynamic_schema_core,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_urlopen(response_data, status=200):
    """Create a mock for urllib.request.urlopen."""
    mock_resp = MagicMock()
    mock_resp.status = status
    mock_resp.read.return_value = json.dumps(response_data).encode("utf-8")
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)
    return mock_resp


# ---------------------------------------------------------------------------
# Token / check_fn
# ---------------------------------------------------------------------------

class TestCheckRequirements:
    @pytest.mark.parametrize("token, expected", [(None, False), ("test-token-123", True)])
    def test_requirements_follow_token(self, monkeypatch, token, expected):
        if token is None:
            monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
        else:
            monkeypatch.setenv("DISCORD_BOT_TOKEN", token)
        assert check_discord_tool_requirements() is expected

    def test_get_bot_token(self, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "  my-token  ")
        assert _get_bot_token() == "my-token"

    def test_multiplex_scope_token_wins_over_process_environment(self, monkeypatch):
        from agent import secret_scope

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "another-profile-token")
        secret_scope.set_multiplex_active(True)
        scope_token = secret_scope.set_secret_scope(
            {"DISCORD_BOT_TOKEN": "  active-profile-token  "}
        )
        try:
            assert _get_bot_token() == "active-profile-token"
            assert check_discord_tool_requirements() is True
        finally:
            secret_scope.reset_secret_scope(scope_token)
            secret_scope.set_multiplex_active(False)

    def test_multiplex_scope_missing_token_fails_closed(self, monkeypatch):
        from agent import secret_scope
        from tools.registry import invalidate_check_fn_cache, registry

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "another-profile-token")
        secret_scope.set_multiplex_active(True)
        scope_token = secret_scope.set_secret_scope({"UNRELATED_SECRET": "value"})
        invalidate_check_fn_cache()
        try:
            assert _get_bot_token() is None
            assert check_discord_tool_requirements() is False
            assert registry.get_definitions({"discord", "discord_admin"}) == []
        finally:
            invalidate_check_fn_cache()
            secret_scope.reset_secret_scope(scope_token)
            secret_scope.set_multiplex_active(False)

    def test_non_multiplex_scope_miss_keeps_environment_compatibility(self, monkeypatch):
        from agent import secret_scope

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "process-token")
        secret_scope.set_multiplex_active(False)
        scope_token = secret_scope.set_secret_scope({"UNRELATED_SECRET": "value"})
        try:
            assert _get_bot_token() == "process-token"
            assert check_discord_tool_requirements() is True
        finally:
            secret_scope.reset_secret_scope(scope_token)

    def test_gateway_tool_prompt_gate_uses_active_profile_token(self, monkeypatch):
        from agent import secret_scope
        from gateway.session import _discord_tools_loaded

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "another-profile-token")
        secret_scope.set_multiplex_active(True)
        scope_token = secret_scope.set_secret_scope({"UNRELATED_SECRET": "value"})
        try:
            with patch("hermes_cli.config.load_config") as load_config:
                assert _discord_tools_loaded() is False
                load_config.assert_not_called()
        finally:
            secret_scope.reset_secret_scope(scope_token)
            secret_scope.set_multiplex_active(False)

# ---------------------------------------------------------------------------
# Channel type names
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Discord API request helper
# ---------------------------------------------------------------------------

class TestDiscordRequest:
    @patch("tools.discord_tool.urllib.request.urlopen")
    def test_get_request(self, mock_urlopen_fn):
        mock_urlopen_fn.return_value = _mock_urlopen({"ok": True})
        result = _discord_request("GET", "/test", "token123")
        assert result == {"ok": True}

        # Verify the request was constructed correctly
        call_args = mock_urlopen_fn.call_args
        req = call_args[0][0]
        assert "https://discord.com/api/v10/test" in req.full_url
        assert req.get_header("Authorization") == "Bot token123"
        assert req.get_method() == "GET"


    @patch("tools.discord_tool.urllib.request.urlopen")
    def test_response_body_size_limit(self, mock_urlopen_fn, monkeypatch):
        monkeypatch.setattr("tools.discord_tool._DISCORD_RESPONSE_BODY_MAX_BYTES", 8)
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b"x" * 9
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen_fn.return_value = mock_resp

        with pytest.raises(DiscordAPIError) as exc_info:
            _discord_request("GET", "/test", "tok")

        assert exc_info.value.status == 502
        assert "response body exceeded 8 bytes" in exc_info.value.body
        mock_resp.read.assert_called_once_with(9)


# ---------------------------------------------------------------------------
# Main handler: validation
# ---------------------------------------------------------------------------

class TestDiscordServerValidation:
    def test_no_token(self, monkeypatch):
        monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "error" in result
        assert "DISCORD_BOT_TOKEN" in result["error"]


    def test_missing_multiple_params(self, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(action="add_role"))
        assert "error" in result
        assert "guild_id" in result["error"]
        assert "user_id" in result["error"]
        assert "role_id" in result["error"]


# ---------------------------------------------------------------------------
# Action: list_channels
# ---------------------------------------------------------------------------

class TestListChannels:
    @patch("tools.discord_tool._discord_request")
    def test_list_channels_organized(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {"id": "10", "name": "General", "type": 4, "position": 0, "parent_id": None},
            {"id": "11", "name": "chat", "type": 0, "position": 0, "parent_id": "10", "topic": "Main chat", "nsfw": False},
            {"id": "12", "name": "voice", "type": 2, "position": 1, "parent_id": "10", "topic": None, "nsfw": False},
            {"id": "13", "name": "no-category", "type": 0, "position": 0, "parent_id": None, "topic": None, "nsfw": False},
        ]
        result = json.loads(discord_admin_handler(action="list_channels", guild_id="111"))
        assert result["total_channels"] == 3  # excludes the category itself
        groups = result["channel_groups"]
        # Uncategorized first
        assert groups[0]["category"] is None
        assert len(groups[0]["channels"]) == 1
        assert groups[0]["channels"][0]["name"] == "no-category"
        # Then the category
        assert groups[1]["category"]["name"] == "General"
        assert len(groups[1]["channels"]) == 2


# ---------------------------------------------------------------------------
# Action: list_roles
# ---------------------------------------------------------------------------

class TestListRoles:
    @patch("tools.discord_tool._discord_request")
    def test_list_roles_sorted(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {"id": "1", "name": "@everyone", "position": 0, "color": 0, "mentionable": False, "managed": False, "hoist": False},
            {"id": "2", "name": "Admin", "position": 2, "color": 16711680, "mentionable": True, "managed": False, "hoist": True},
            {"id": "3", "name": "Mod", "position": 1, "color": 255, "mentionable": True, "managed": False, "hoist": True},
        ]
        result = json.loads(discord_admin_handler(action="list_roles", guild_id="111"))
        assert result["count"] == 3
        # Should be sorted by position descending
        assert result["roles"][0]["name"] == "Admin"
        assert result["roles"][0]["color"] == "#ff0000"
        assert result["roles"][1]["name"] == "Mod"
        assert result["roles"][2]["name"] == "@everyone"


# ---------------------------------------------------------------------------
# Action: search_members
# ---------------------------------------------------------------------------

class TestSearchMembers:
    @patch("tools.discord_tool._discord_request")
    def test_search_members_limit_capped(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = []
        discord_core(action="search_members", guild_id="111", query="x", limit=200)
        call_params = mock_req.call_args[1]["params"]
        assert call_params["limit"] == "100"  # Capped at 100


# ---------------------------------------------------------------------------
# Action: fetch_messages
# ---------------------------------------------------------------------------

class TestFetchMessages:
    @patch("tools.discord_tool._discord_request")
    def test_fetch_messages(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {
                "id": "1001",
                "content": "Hello world",
                "author": {"id": "42", "username": "user1", "global_name": "User One", "bot": False},
                "timestamp": "2024-01-01T12:00:00Z",
                "edited_timestamp": None,
                "attachments": [],
                "pinned": False,
            },
        ]
        result = json.loads(discord_core(action="fetch_messages", channel_id="11"))
        assert result["count"] == 1
        assert result["messages"][0]["content"] == "Hello world"
        assert result["messages"][0]["author"]["username"] == "user1"


# ---------------------------------------------------------------------------
# Action: create_thread
# ---------------------------------------------------------------------------

class TestCreateThread:
    @patch("tools.discord_tool._discord_request")
    def test_create_standalone_thread(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "800", "name": "New Thread"}
        result = json.loads(discord_core(action="create_thread", channel_id="11", name="New Thread"))
        assert result["success"] is True
        assert result["thread_id"] == "800"
        # Verify the API call
        mock_req.assert_called_once_with(
            "POST", "/channels/11/threads", "test-token",
            body={"name": "New Thread", "auto_archive_duration": 1440, "type": 11},
        )

    @patch("tools.discord_tool._discord_request")
    def test_create_thread_from_message(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "801", "name": "Discussion"}
        result = json.loads(discord_core(
            action="create_thread", channel_id="11", name="Discussion", message_id="1001",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "POST", "/channels/11/messages/1001/threads", "test-token",
            body={"name": "Discussion", "auto_archive_duration": 1440},
        )


# ---------------------------------------------------------------------------
# Actions: edit_message / add_reaction / remove_reaction
# ---------------------------------------------------------------------------

class TestEditMessage:
    @patch("tools.discord_tool._discord_request")
    def test_edit_message_content(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "99", "content": "Edited!"}
        result = json.loads(discord_admin_handler(
            action="edit_message", channel_id="11", message_id="99", content="Edited!",
        ))
        assert result["success"] is True
        assert result["content"] == "Edited!"
        mock_req.assert_called_once_with(
            "PATCH", "/channels/11/messages/99", "test-token",
            body={"content": "Edited!"},
        )

    @patch("tools.discord_tool._discord_request")
    def test_edit_message_no_fields_error(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(
            action="edit_message", channel_id="11", message_id="99",
        ))
        assert "error" in result
        assert "No edit fields" in result["error"]


class TestReactions:
    @patch("tools.discord_tool._discord_request")
    def test_add_reaction(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="add_reaction", channel_id="11", message_id="99", emoji="👍",
        ))
        assert result["success"] is True
        call_args = mock_req.call_args
        assert call_args[0][0] == "PUT"
        assert "reactions/%F0%9F%91%8D/@me" in call_args[0][1]

    @patch("tools.discord_tool._discord_request")
    def test_remove_reaction(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="remove_reaction", channel_id="11", message_id="99", emoji="🔥",
        ))
        assert result["success"] is True
        call_args = mock_req.call_args
        assert call_args[0][0] == "DELETE"
        assert "reactions/%F0%9F%94%A5/@me" in call_args[0][1]


# ---------------------------------------------------------------------------
# Actions: thread management
# ---------------------------------------------------------------------------

class TestThreadManagement:
    @patch("tools.discord_tool._discord_request")
    def test_archive_thread(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="archive_thread", channel_id="800",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/channels/800", "test-token", body={"archived": True},
        )

    @patch("tools.discord_tool._discord_request")
    def test_unarchive_thread(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="unarchive_thread", channel_id="800",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/channels/800", "test-token", body={"archived": False},
        )

    @patch("tools.discord_tool._discord_request")
    def test_delete_thread(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="delete_thread", channel_id="800",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "DELETE", "/channels/800", "test-token",
        )

    @patch("tools.discord_tool._discord_request")
    def test_list_thread_members(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {"user_id": "1", "join_timestamp": "2024-01-01", "flags": 0},
            {"user_id": "2", "join_timestamp": "2024-01-02", "flags": 1},
        ]
        result = json.loads(discord_admin_handler(
            action="list_thread_members", channel_id="800",
        ))
        assert result["count"] == 2
        assert result["members"][0]["user_id"] == "1"
        mock_req.assert_called_once_with(
            "GET", "/channels/800/thread-members", "test-token",
        )


# ---------------------------------------------------------------------------
# Actions: scheduled events
# ---------------------------------------------------------------------------

class TestScheduledEvents:
    @patch("tools.discord_tool._discord_request")
    def test_list_scheduled_events(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {
                "id": "100",
                "name": "Town Hall",
                "description": "Monthly meeting",
                "scheduled_start_time": "2024-06-01T18:00:00Z",
                "scheduled_end_time": None,
                "privacy_level": 2,
                "status": 1,
                "entity_type": 2,
                "entity_id": None,
                "creator_id": "42",
                "user_count": 5,
            }
        ]
        result = json.loads(discord_admin_handler(
            action="list_scheduled_events", guild_id="111",
        ))
        assert result["count"] == 1
        assert result["events"][0]["name"] == "Town Hall"
        mock_req.assert_called_once_with(
            "GET", "/guilds/111/scheduled-events", "test-token", params={"with_user_count": "true"},
        )

    @patch("tools.discord_tool._discord_request")
    def test_create_scheduled_event_voice(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "101", "name": "Voice Event", "scheduled_start_time": "2024-06-01T18:00:00Z"}
        result = json.loads(discord_admin_handler(
            action="create_scheduled_event",
            guild_id="111",
            name="Voice Event",
            scheduled_start_time="2024-06-01T18:00:00Z",
            channel_id="22",
            event_type="voice",
        ))
        assert result["success"] is True
        assert result["event_id"] == "101"
        mock_req.assert_called_once()
        call_args = mock_req.call_args
        assert call_args[0][0] == "POST"
        assert call_args[0][1] == "/guilds/111/scheduled-events"
        assert call_args[1]["body"]["name"] == "Voice Event"
        assert call_args[1]["body"]["entity_type"] == 2
        assert call_args[1]["body"]["channel_id"] == "22"

    @patch("tools.discord_tool._discord_request")
    def test_create_scheduled_event_external_no_location(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(
            action="create_scheduled_event",
            guild_id="111",
            name="External Event",
            scheduled_start_time="2024-06-01T18:00:00Z",
            event_type="external",
        ))
        assert "error" in result
        assert "location" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_edit_scheduled_event(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "100", "name": "Updated Event"}
        result = json.loads(discord_admin_handler(
            action="edit_scheduled_event",
            guild_id="111",
            event_id="100",
            name="Updated Event",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/guilds/111/scheduled-events/100", "test-token",
            body={"name": "Updated Event"},
        )

    @patch("tools.discord_tool._discord_request")
    def test_edit_scheduled_event_no_fields_error(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(
            action="edit_scheduled_event", guild_id="111", event_id="100",
        ))
        assert "error" in result
        assert "No edit fields" in result["error"]

    @patch("tools.discord_tool._discord_request")
    def test_delete_scheduled_event(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="delete_scheduled_event", guild_id="111", event_id="100",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "DELETE", "/guilds/111/scheduled-events/100", "test-token",
        )


# ---------------------------------------------------------------------------
# Actions: send_message / crosspost_message / create_poll
# ---------------------------------------------------------------------------

class TestSendMessage:
    @patch("tools.discord_tool._discord_request")
    def test_send_message(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "200", "channel_id": "11"}
        result = json.loads(discord_admin_handler(
            action="send_message", channel_id="11", content="Hello world",
        ))
        assert result["success"] is True
        assert result["message_id"] == "200"
        mock_req.assert_called_once_with(
            "POST", "/channels/11/messages", "test-token",
            body={"content": "Hello world"},
        )

    @patch("tools.discord_tool._discord_request")
    def test_send_message_reply(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "201", "channel_id": "11"}
        result = json.loads(discord_admin_handler(
            action="send_message", channel_id="11", content="Replying",
            reply_to_message_id="99",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "POST", "/channels/11/messages", "test-token",
            body={"content": "Replying", "message_reference": {"message_id": "99"}},
        )

    @patch("tools.discord_tool._discord_request")
    def test_send_message_no_content_error(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(
            action="send_message", channel_id="11",
        ))
        assert "error" in result
        assert "content" in result["error"]


class TestCrosspostMessage:
    @patch("tools.discord_tool._discord_request")
    def test_crosspost_message(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "99"}
        result = json.loads(discord_admin_handler(
            action="crosspost_message", channel_id="11", message_id="99",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "POST", "/channels/11/messages/99/crosspost", "test-token",
        )


class TestCreatePoll:
    @patch("tools.discord_tool._discord_request")
    def test_create_poll(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "300", "channel_id": "11", "poll": {"question": {"text": "Yes or No?"}}}
        result = json.loads(discord_admin_handler(
            action="create_poll", channel_id="11",
            poll_question="Yes or No?",
            poll_answers="Yes,No,Maybe",
            poll_duration=48,
            poll_multiselect=True,
        ))
        assert result["success"] is True
        assert result["poll"] is True
        call_args = mock_req.call_args
        assert call_args[0][0] == "POST"
        body = call_args[1]["body"]
        assert body["poll"]["question"]["text"] == "Yes or No?"
        assert len(body["poll"]["answers"]) == 3
        assert body["poll"]["answers"][0]["poll_media"]["text"] == "Yes"
        assert body["poll"]["duration"] == 48
        assert body["poll"]["allow_multiselect"] is True

    @patch("tools.discord_tool._discord_request")
    def test_create_poll_too_few_answers(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(
            action="create_poll", channel_id="11",
            poll_question="One answer?",
            poll_answers="Only",
        ))
        assert "error" in result
        assert "2-10 answers" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_create_poll_no_question_error(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(
            action="create_poll", channel_id="11",
            poll_answers="A,B",
        ))
        assert "error" in result
        assert "poll_question" in result["error"]
        mock_req.assert_not_called()


# ---------------------------------------------------------------------------
# Actions: add_role / remove_role
# ---------------------------------------------------------------------------

class TestRoleManagement:
    @patch("tools.discord_tool._discord_request")
    def test_add_role(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="add_role", guild_id="111", user_id="42", role_id="2",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PUT", "/guilds/111/members/42/roles/2", "test-token",
        )

    @patch("tools.discord_tool._discord_request")
    def test_remove_role(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="remove_role", guild_id="111", user_id="42", role_id="2",
        ))
        assert result["success"] is True


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    @patch("tools.discord_tool._discord_request")
    def test_api_error_handled(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = DiscordAPIError(403, '{"message": "Missing Access"}')
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "error" in result
        assert "403" in result["error"]

    @patch("tools.discord_tool._discord_request")
    def test_unexpected_error_handled_core(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = RuntimeError("something broke")
        result = json.loads(discord_core(action="fetch_messages", channel_id="11"))
        assert "error" in result
        assert "something broke" in result["error"]


# ---------------------------------------------------------------------------
# Actions: voice management
# ---------------------------------------------------------------------------

class TestVoiceManagement:
    @patch("tools.discord_tool._discord_request")
    def test_mute_member(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="mute_member", guild_id="111", user_id="42",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/guilds/111/members/42", "test-token", body={"mute": True},
        )

    @patch("tools.discord_tool._discord_request")
    def test_unmute_member(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="unmute_member", guild_id="111", user_id="42",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/guilds/111/members/42", "test-token", body={"mute": False},
        )

    @patch("tools.discord_tool._discord_request")
    def test_move_member(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="move_member", guild_id="111", user_id="42", channel_id="22",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/guilds/111/members/42", "test-token", body={"channel_id": "22"},
        )

    @patch("tools.discord_tool._discord_request")
    def test_move_member_no_channel_error(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(
            action="move_member", guild_id="111", user_id="42",
        ))
        assert "error" in result
        assert "channel_id" in result["error"]  # caught by _REQUIRED_PARAMS

    @patch("tools.discord_tool._discord_request")
    def test_disconnect_member(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(
            action="disconnect_member", guild_id="111", user_id="42",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/guilds/111/members/42", "test-token", body={"channel_id": None},
        )


# ---------------------------------------------------------------------------
# Actions: add_role / remove_role
# ---------------------------------------------------------------------------

class TestRegistration:

    def test_all_actions_covered(self):
        """Core + admin actions should cover all known actions."""
        assert set(_CORE_ACTIONS.keys()) | set(_ADMIN_ACTIONS.keys()) == set(_ACTIONS.keys())
        assert set(_CORE_ACTIONS.keys()) & set(_ADMIN_ACTIONS.keys()) == set()


# ---------------------------------------------------------------------------
# Toolset: discord / discord_admin only in hermes-discord
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Capability detection (privileged intents)
# ---------------------------------------------------------------------------

class TestCapabilityDetection:
    def setup_method(self):
        _reset_capability_cache()

    def teardown_method(self):
        _reset_capability_cache()

    @patch("tools.discord_tool._discord_request")
    def test_both_intents_enabled(self, mock_req):
        # flags: GUILD_MEMBERS (1<<14) + MESSAGE_CONTENT (1<<18) = 278528
        mock_req.return_value = {"flags": (1 << 14) | (1 << 18)}
        caps = _fetch_capabilities("tok")
        assert caps["has_members_intent"] is True
        assert caps["has_message_content"] is True
        assert caps["detected"] is True


    @patch("tools.discord_tool._discord_request")
    def test_detection_failure_is_permissive(self, mock_req):
        """If detection fails (network/401/revoked token), expose everything
        and let runtime errors surface. Silent failure should never hide
        actions the bot actually has."""
        mock_req.side_effect = DiscordAPIError(401, "unauthorized")
        caps = _fetch_capabilities("tok")
        assert caps["detected"] is False
        assert caps["has_members_intent"] is True
        assert caps["has_message_content"] is True


class TestNonBlockingCapabilityDetection:
    """The schema-build path must never block on a discord.com HTTP call.

    ``_detect_capabilities_nonblocking`` resolves memory cache → disk cache →
    permissive default (+ background detect), keeping the ~2s blocking
    detection off the first-token critical path (TTFT fix, July 2026).
    """

    def setup_method(self):
        _reset_capability_cache()

    def teardown_method(self):
        _reset_capability_cache()

    def test_memory_cache_hit_no_network(self):
        from tools.discord_tool import _capability_cache, _detect_capabilities_nonblocking
        caps_in = {"has_members_intent": False, "has_message_content": True, "detected": True}
        _capability_cache["tok"] = caps_in
        with patch("tools.discord_tool._discord_request") as mock_req:
            caps = _detect_capabilities_nonblocking("tok")
        assert caps == caps_in
        mock_req.assert_not_called()


    def test_disk_cache_expires(self, tmp_path, monkeypatch):
        import time as _time

        import tools.discord_tool as dt
        monkeypatch.setattr(
            dt, "_capability_disk_cache_path",
            lambda: tmp_path / "discord_capabilities.json",
        )
        caps_in = {"has_members_intent": True, "has_message_content": True, "detected": True}
        dt._save_caps_to_disk("tok", caps_in)
        # Rewrite timestamp to be stale
        import json as _json
        p = tmp_path / "discord_capabilities.json"
        data = _json.loads(p.read_text())
        for entry in data.values():
            entry["ts"] = _time.time() - dt._CAPABILITY_DISK_TTL_SECONDS - 10
        p.write_text(_json.dumps(data))
        assert dt._load_caps_from_disk("tok") is None

    def test_cache_is_keyed_by_token(self, tmp_path, monkeypatch):
        """Regression: token A's capabilities must not leak to token B.

        A single global cache once served the first token's capabilities to every
        later token, producing wrong schema gating for rotated or multi-token
        deployments. Both the memory cache and the disk cache are per-token.
        """
        import tools.discord_tool as dt
        monkeypatch.setattr(
            dt, "_capability_disk_cache_path",
            lambda: tmp_path / "discord_capabilities.json",
        )
        dt._save_caps_to_disk(
            "tok_a", {"has_members_intent": True, "has_message_content": True, "detected": True})
        dt._save_caps_to_disk(
            "tok_b", {"has_members_intent": False, "has_message_content": False, "detected": True})

        with patch("tools.discord_tool._discord_request") as mock_req, \
             patch("tools.discord_tool.threading.Thread") as mock_thread:
            caps_a = dt._detect_capabilities_nonblocking("tok_a")
            caps_b = dt._detect_capabilities_nonblocking("tok_b")
            assert caps_a["has_members_intent"] is True
            assert caps_a["has_message_content"] is True
            assert caps_b["has_members_intent"] is False
            assert caps_b["has_message_content"] is False

            # Repeat calls are served from each token's own memory entry, not disk.
            monkeypatch.setattr(dt, "_load_caps_from_disk", lambda _token: None)
            assert dt._detect_capabilities_nonblocking("tok_a") == caps_a
            assert dt._detect_capabilities_nonblocking("tok_b") == caps_b
        mock_req.assert_not_called()
        mock_thread.assert_not_called()

    def test_schema_build_uses_nonblocking_path(self, monkeypatch):
        """get_dynamic_schema_core must not call the blocking detection."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        with patch("tools.discord_tool._load_caps_from_disk", return_value=None), \
             patch("tools.discord_tool.threading.Thread") as mock_thread, \
             patch("tools.discord_tool._discord_request") as mock_req:
            schema = get_dynamic_schema_core()
        # No blocking HTTP call happened on the schema-build path
        mock_req.assert_not_called()
        # Background detection was scheduled exactly once
        assert mock_thread.call_count == 1
        assert schema is not None
        actions = set(schema["parameters"]["properties"]["action"]["enum"])
        assert actions == set(_CORE_ACTIONS.keys())  # permissive default


# ---------------------------------------------------------------------------
# Config allowlist
# ---------------------------------------------------------------------------

class TestConfigAllowlist:
    @pytest.fixture(autouse=True)
    def _reset_tools_logger(self):
        """Restore the ``tools`` logger level after cross-test pollution.

        ``AIAgent(quiet_mode=True)`` globally sets ``tools`` and
        ``tools.*`` children to ``ERROR`` (see run_agent.py quiet_mode
        block).  A persistent test process keeps that setting, so a
        streaming test will silence WARNING-level logs from
        ``tools.discord_tool`` for every test that follows.  Reset here so
        ``caplog`` can capture warnings regardless of earlier tests.
        """
        import logging as _logging
        _prev_tools = _logging.getLogger("tools").level
        _prev_dt = _logging.getLogger("tools.discord_tool").level
        _logging.getLogger("tools").setLevel(_logging.NOTSET)
        _logging.getLogger("tools.discord_tool").setLevel(_logging.NOTSET)
        try:
            yield
        finally:
            _logging.getLogger("tools").setLevel(_prev_tools)
            _logging.getLogger("tools.discord_tool").setLevel(_prev_dt)

    def test_empty_string_returns_none(self, monkeypatch):
        """Empty config means no allowlist — all actions visible."""
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        assert _load_allowed_actions_config() is None

    def test_comma_separated_string(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds,list_channels,fetch_messages"}},
        )
        result = _load_allowed_actions_config()
        assert result == ["list_guilds", "list_channels", "fetch_messages"]


    def test_config_load_failure_is_permissive(self, monkeypatch):
        """If config can't be loaded at all, fall back to None (all allowed)."""
        def bad_load():
            raise RuntimeError("disk gone")
        monkeypatch.setattr("hermes_cli.config.load_config", bad_load)
        assert _load_allowed_actions_config() is None


# ---------------------------------------------------------------------------
# Action filtering combines intents + allowlist
# ---------------------------------------------------------------------------

class TestAvailableActions:
    def test_all_available_when_unrestricted(self):
        caps = {"detected": True, "has_members_intent": True, "has_message_content": True}
        assert _available_actions(caps, None) == list(_ACTIONS.keys())

    def test_no_members_intent_hides_member_actions(self):
        caps = {"detected": True, "has_members_intent": False, "has_message_content": True}
        actions = _available_actions(caps, None)
        assert "search_members" not in actions
        assert "member_info" not in actions
        # fetch_messages stays — MESSAGE_CONTENT affects content field but action works
        assert "fetch_messages" in actions

    def test_allowlist_intersects_with_intents(self):
        """Allowlist can only narrow — not re-enable intent-gated actions."""
        caps = {"detected": True, "has_members_intent": False, "has_message_content": True}
        allowlist = ["list_guilds", "search_members", "fetch_messages"]
        actions = _available_actions(caps, allowlist)
        # search_members gated by intent → stripped even though allowlisted;
        # result stays in canonical order regardless of allowlist order
        assert actions == ["list_guilds", "fetch_messages"]


# ---------------------------------------------------------------------------
# Dynamic schema build (integration of intents + config)
# ---------------------------------------------------------------------------

class TestDynamicSchema:
    def setup_method(self):
        _reset_capability_cache()

    def teardown_method(self):
        _reset_capability_cache()

    @patch("tools.discord_tool._discord_request")
    def test_no_token_returns_none(self, mock_req, monkeypatch):
        monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
        assert get_dynamic_schema_core() is None
        assert get_dynamic_schema_admin() is None
        mock_req.assert_not_called()


    @patch("tools.discord_tool._discord_request")
    def test_no_members_intent_hides_search_members_from_core(
        self, mock_req, monkeypatch,
    ):
        """search_members is a core action gated by GUILD_MEMBERS intent."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.return_value = {"flags": 1 << 18}  # only MESSAGE_CONTENT
        # Warm the capability cache — schema builds are non-blocking and use
        # the permissive default until detection has completed (background
        # thread + disk cache); filtering applies once caps are known.
        import tools.discord_tool as dt
        dt._capability_cache["tok"] = _fetch_capabilities("tok")
        schema = get_dynamic_schema_core()
        actions = schema["parameters"]["properties"]["action"]["enum"]
        assert "search_members" not in actions

    @patch("tools.discord_tool._discord_request")
    def test_config_allowlist_narrows_admin_schema(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds,list_channels"}},
        )
        mock_req.return_value = {"flags": (1 << 14) | (1 << 18)}
        schema = get_dynamic_schema_admin()
        actions = schema["parameters"]["properties"]["action"]["enum"]
        assert actions == ["list_guilds", "list_channels"]

    @patch("tools.discord_tool._discord_request")
    def test_empty_allowlist_with_valid_values_hides_tools(self, mock_req, monkeypatch):
        """If the allowlist resolves to zero valid actions (e.g. all names
        were typos), get_dynamic_schema returns None so the tool is dropped."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "typo_one,typo_two"}},
        )
        mock_req.return_value = {"flags": (1 << 14) | (1 << 18)}
        assert get_dynamic_schema_core() is None
        assert get_dynamic_schema_admin() is None


# ---------------------------------------------------------------------------
# Runtime allowlist enforcement (defense in depth — schema already filtered)
# ---------------------------------------------------------------------------

class TestRuntimeAllowlistEnforcement:
    @patch("tools.discord_tool._discord_request")
    def test_denied_action_blocked_at_runtime(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds"}},
        )
        result = json.loads(discord_admin_handler(action="add_role", guild_id="1", user_id="2", role_id="3"))
        assert "error" in result
        assert "disabled by config" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_allowed_action_proceeds(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds"}},
        )
        mock_req.return_value = []
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "guilds" in result


# ---------------------------------------------------------------------------
# 403 enrichment
# ---------------------------------------------------------------------------

class Test403Enrichment:
    @patch("tools.discord_tool._discord_request")
    def test_403_in_runtime_is_enriched(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.side_effect = DiscordAPIError(403, '{"message":"Missing Permissions"}')
        result = json.loads(discord_admin_handler(
            action="add_role", guild_id="1", user_id="2", role_id="3",
        ))
        assert "error" in result
        assert "MANAGE_ROLES" in result["error"]
        assert "Missing Permissions" in result["error"]  # Raw body preserved

    @patch("tools.discord_tool._discord_request")
    def test_non_403_errors_are_not_enriched(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.side_effect = DiscordAPIError(500, "server error")
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "500" in result["error"]
        assert "MANAGE_ROLES" not in result["error"]


# ---------------------------------------------------------------------------
# model_tools integration — dynamic schema replaces static
# ---------------------------------------------------------------------------

class TestModelToolsIntegration:
    def setup_method(self):
        _reset_capability_cache()
        from tools.schemas import _clear_tool_defs_cache
        from tools.registry import invalidate_check_fn_cache
        _clear_tool_defs_cache()
        invalidate_check_fn_cache()

    def teardown_method(self):
        _reset_capability_cache()
        from tools.schemas import _clear_tool_defs_cache
        from tools.registry import invalidate_check_fn_cache
        _clear_tool_defs_cache()
        invalidate_check_fn_cache()

    @patch("tools.discord_tool._discord_request")
    def test_discord_admin_schema_rebuilt_by_get_tool_definitions(
        self, mock_req, monkeypatch,
    ):
        """When tools.schemas.get_tool_definitions runs with discord_admin
        available, it should replace the static schema with the dynamic one."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds,server_info"}},
        )
        # Bot without GUILD_MEMBERS intent
        mock_req.return_value = {"flags": 0}

        from tools.schemas import get_tool_definitions
        # skip_tool_search_assembly: this test exercises the dynamic schema
        # rebuild; under tiered disclosure the discord tools defer behind the
        # bridge, but the rebuilt schema is what tool_describe serves.
        tools = get_tool_definitions(enabled_toolsets=["hermes-discord"], quiet_mode=True,
                                     skip_tool_search_assembly=True)
        discord_admin_tool = next(
            (t for t in tools if t.get("function", {}).get("name") == "discord_admin"),
            None,
        )
        assert discord_admin_tool is not None, "discord_admin should be in the schema"
        actions = discord_admin_tool["function"]["parameters"]["properties"]["action"]["enum"]
        assert actions == ["list_guilds", "server_info"]

    @patch("tools.discord_tool._discord_request")
    def test_discord_tools_dropped_when_allowlist_empties_them(
        self, mock_req, monkeypatch,
    ):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "all_bogus_names"}},
        )
        mock_req.return_value = {"flags": 0}

        from model_tools import get_tool_definitions
        tools = get_tool_definitions(enabled_toolsets=["hermes-discord"], quiet_mode=True)
        names = [t.get("function", {}).get("name") for t in tools]
        assert "discord" not in names
        assert "discord_admin" not in names
        assert "discord_server" not in names


# ---------------------------------------------------------------------------
# Snowflake ID validation
# ---------------------------------------------------------------------------

class TestSnowflakeValidation:
    """Regression tests for Discord snowflake ID validation (issue #36652)."""

    def test_valid_snowflake_accepted(self):
        """Numeric strings of 1-20 digits should pass validation."""
        from tools.discord_tool import _validate_snowflake
        # Should not raise
        _validate_snowflake("123456789012345678", "channel_id")
        _validate_snowflake("1", "id")
        _validate_snowflake("99999999999999999999", "id")  # 20 digits

    def test_empty_string_rejected(self):
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("", "channel_id")

    def test_slash_in_id_rejected(self):
        """IDs containing '/' could cause path traversal."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("123/456", "channel_id")

    def test_question_mark_rejected(self):
        """IDs containing '?' could inject query parameters."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord guild_id"):
            _validate_snowflake("123?evil=true", "guild_id")

    def test_letters_rejected(self):
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord message_id"):
            _validate_snowflake("abc123", "message_id")

    def test_fullwidth_unicode_digits_rejected(self):
        """Unicode decimal digits match ``\\d`` in Python but are not ASCII snowflakes."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("１２３", "channel_id")

    def test_trailing_newline_rejected(self):
        """``$`` matches before a final newline; validation must anchor the whole string."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("123\n", "channel_id")

    def test_too_long_rejected(self):
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord user_id"):
            _validate_snowflake("1" * 21, "user_id")  # 21 digits

    @patch("tools.discord_tool._discord_request")
    def test_invalid_guild_id_returns_error(self, mock_req, monkeypatch):
        """Invalid IDs should return a JSON error, not crash."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_admin_handler(action="server_info", guild_id="../../etc")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord guild_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_invalid_channel_id_in_fetch_messages(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_core(action="fetch_messages", channel_id="bad?id=1")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord channel_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_invalid_message_id_in_delete(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_admin_handler(
            action="delete_message", channel_id="123456789", message_id="../secret")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord message_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_fullwidth_digit_guild_id_returns_error_without_request(self, mock_req, monkeypatch):
        """A full-width digit guild_id must fail validation before any HTTP call."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_admin_handler(action="server_info", guild_id="１２３４５")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord guild_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_valid_ids_pass_through(self, mock_req, monkeypatch):
        """Valid snowflake IDs should reach the API call."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"id": "123456789", "name": "test", "type": 0}
        result = discord_admin_handler(action="channel_info", channel_id="123456789")
        data = json.loads(result)
        assert "error" not in data
        mock_req.assert_called_once()

    @pytest.mark.parametrize("action, kwargs, field", [
        ("create_thread", {"name": "t", "message_id": "1/../2"}, "message_id"),
        ("fetch_messages", {"before": "1?x=y"}, "before"),
        ("fetch_messages", {"after": "１２３"}, "after"),
    ])
    @patch("tools.discord_tool._discord_request")
    def test_invalid_optional_id_returns_error_without_request(
            self, mock_req, monkeypatch, action, kwargs, field):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        data = json.loads(discord_core(action=action, channel_id="11", **kwargs))
        assert f"Invalid Discord {field}" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_valid_pagination_ids_reach_request(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = []
        data = json.loads(discord_core(
            action="fetch_messages", channel_id="11", before="1001", after="999"))
        assert "error" not in data
        assert mock_req.call_args.kwargs["params"] == {"limit": "50", "before": "1001", "after": "999"}


# ---------------------------------------------------------------------------
# Adapter signature regression guard — catches rebase-silent drops of
# upstream params in discord-p2's heavily modified adapter.py
# ---------------------------------------------------------------------------

_ADAPTER_PATH = Path(__file__).parents[2] / "plugins" / "platforms" / "discord" / "adapter.py"
_VIEW_PATH = Path(__file__).parents[2] / "plugins" / "platforms" / "discord" / "adapter_exec_approval_view.py"


class TestAdapterSignatures:
    """Verify known upstream method signatures survived the discord-p2 rebase.

    The P1+P2 expansion rewrites large sections of adapter.py.  Small
    upstream additions to shared methods (like ``allow_permanent`` on
    ``send_exec_approval`` / ``_send_exec_approval_prompt``) can be silently lost
    during ``update-hermes`` because git auto-merges non-conflicting regions.
    """

    @pytest.fixture(scope="class")
    def source(self) -> str:
        return _ADAPTER_PATH.read_text()

    @pytest.fixture(scope="class")
    def view_source(self) -> str:
        return _VIEW_PATH.read_text() if _VIEW_PATH.exists() else _ADAPTER_PATH.read_text()

    # -- send_exec_approval / _send_exec_approval_prompt -------------------

    def test_send_exec_approval_has_allow_permanent(self, source: str) -> None:
        assert "allow_permanent" in source, (
            "adapter is missing allow_permanent parameter forwarding"
        )

    def test_send_exec_approval_has_smart_denied(self, source: str) -> None:
        assert "smart_denied" in source, (
            "adapter is missing smart_denied parameter forwarding"
        )

    # -- ExecApprovalView --------------------------------------------------

    def test_exec_approval_view_has_allow_permanent(self, view_source: str) -> None:
        assert "allow_permanent" in view_source, (
            "ExecApprovalView is missing allow_permanent"
        )

    def test_exec_approval_view_has_smart_denied(self, view_source: str) -> None:
        assert "smart_denied" in view_source, (
            "ExecApprovalView is missing smart_denied"
        )

    def test_approval_file_exists(self) -> None:
        assert _ADAPTER_PATH.is_file(), (
            f"Adapter file not found at {_ADAPTER_PATH}"
        )
