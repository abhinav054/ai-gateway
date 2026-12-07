import json
import unittest
from ai_gateway import claude
from ai_gateway.config import Gateway


class ClaudeTranslationTests(unittest.TestCase):
    def test_url_and_old_gateway_compatibility(self):
        self.assertEqual(claude.messages_url('https://bedrock-mantle.ap-south-1.api.aws/v1'), 'https://bedrock-mantle.ap-south-1.api.aws/anthropic/v1/messages')
        self.assertEqual(claude.messages_url('https://api.anthropic.com'), 'https://api.anthropic.com/v1/messages')
        self.assertEqual(Gateway.model_validate({'routes': [{'name': 'a', 'api_key': 'x', 'base_url': 'https://example.com'}]}).routes[0].api_type, 'openai')

    def test_request_with_tools_and_results(self):
        value = claude.convert_request({'model': 'anthropic.claude-sonnet', 'messages': [
            {'role': 'system', 'content': 'Be brief'}, {'role': 'user', 'content': 'Hi'},
            {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{"x":1}'}}]},
            {'role': 'tool', 'tool_call_id': 'call1', 'content': 'ok'}],
            'tools': [{'type': 'function', 'function': {'name': 'lookup', 'parameters': {'type': 'object'}}}], 'tool_choice': 'required'})
        self.assertEqual(value['system'][0]['text'], 'Be brief')
        self.assertEqual(value['messages'][1]['content'][0]['input'], {'x': 1})
        self.assertEqual(value['messages'][2]['content'][0]['tool_use_id'], 'call1')
        self.assertEqual(value['tool_choice']['type'], 'any')
        self.assertEqual(value['max_tokens'], 4096)
        with self.assertRaises(ValueError):
            claude.convert_request({'model': 'x', 'messages': [], 'response_format': {}})

    def test_response_and_stream_tool_calls(self):
        data = {'id': 'msg1', 'content': [{'type': 'text', 'text': 'hi'}, {'type': 'tool_use', 'id': 't1', 'name': 'go', 'input': {'a': 1}}], 'stop_reason': 'tool_use', 'usage': {'input_tokens': 5, 'output_tokens': 3}}
        converted = claude.completion(data, 'claude')
        self.assertEqual(converted['choices'][0]['finish_reason'], 'tool_calls')
        self.assertEqual(json.loads(converted['choices'][0]['message']['tool_calls'][0]['function']['arguments']), {'a': 1})
        self.assertEqual(converted['usage']['total_tokens'], 8)
        stream = claude.StreamTranslator('claude', True)
        events = [{'type': 'message_start', 'message': {'id': 'msg1', 'usage': {'input_tokens': 5}}},
                  {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'tool_use', 'id': 't1', 'name': 'go'}},
                  {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'input_json_delta', 'partial_json': '{"a":1}'}},
                  {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use'}, 'usage': {'output_tokens': 3}}, {'type': 'message_stop'}]
        chunks = [chunk for event in events for chunk in stream.event(event)]
        self.assertEqual(chunks[-1], b'data: [DONE]\n\n')
        self.assertEqual(json.loads(chunks[-2][6:])['usage']['total_tokens'], 8)
        self.assertEqual(json.loads(chunks[2][6:])['choices'][0]['delta']['tool_calls'][0]['function']['arguments'], '{"a":1}')


class ClaudeProxyTests(unittest.IsolatedAsyncioTestCase):
    async def test_gateway_translates_and_records_usage(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import httpx
        from ai_gateway import app as gateway
        from ai_gateway.keys import create_and_store_key
        from ai_gateway.storage import SQLiteKeyStore, SQLiteUsageStore
        calls = []
        async def upstream(request):
            calls.append(request)
            return httpx.Response(200, json={'id': 'msg1', 'content': [{'type': 'text', 'text': 'hello'}], 'stop_reason': 'end_turn', 'usage': {'input_tokens': 4, 'output_tokens': 2}})
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteKeyStore(Path(directory) / 'db')
            store.initialize()
            store.upsert_gateway(Gateway.model_validate({'id': 'test', 'routes': [{'name': 'claude', 'api_type': 'claude_messages', 'api_key': 'upstream-secret', 'base_url': 'https://bedrock-mantle.ap-south-1.api.aws'}], 'config': {'guardrails_enabled': False}}))
            token = create_and_store_key(store=store, gateway_id='test')
            usage = SQLiteUsageStore(store.path)
            usage.initialize()
            async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as upstream_client:
                with patch.object(gateway.app.state, 'key_store', store, create=True), patch.object(gateway.app.state, 'usage_store', usage, create=True), patch.object(gateway.app.state, 'http', upstream_client, create=True), patch.object(gateway.app.state, 'rate_limited_until', {}, create=True):
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url='http://gateway') as client:
                        response = await client.post('/v1/chat/completions', headers={'Authorization': 'Bearer ' + token}, json={'model': 'anthropic.claude-test', 'messages': [{'role': 'user', 'content': 'hello'}]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['choices'][0]['message']['content'], 'hello')
        self.assertEqual(response.json()['usage']['total_tokens'], 6)
        self.assertEqual(str(calls[0].url), 'https://bedrock-mantle.ap-south-1.api.aws/anthropic/v1/messages')
        self.assertEqual(calls[0].headers['anthropic-version'], '2023-06-01')
        self.assertEqual(calls[0].headers['authorization'], 'Bearer upstream-secret')
