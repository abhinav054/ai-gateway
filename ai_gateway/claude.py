"""Translate the supported OpenAI Chat Completions subset to Claude Messages."""
import json
import time
from urllib.parse import urlsplit


def messages_url(base):
    base = base.rstrip('/')
    host = urlsplit(base).hostname or ''
    if '.api.aws' in host and host.startswith('bedrock-mantle.'):
        base = base.removesuffix('/v1').removesuffix('/anthropic') + '/anthropic'
    if not base.endswith('/v1'):
        base += '/v1'
    return base + '/messages'


def convert_request(payload):
    if not isinstance(payload.get('model'), str) or not isinstance(payload.get('messages'), list):
        raise ValueError('model and messages are required')
    allowed = {'model', 'messages', 'max_tokens', 'max_completion_tokens', 'stream', 'stream_options', 'temperature', 'top_p', 'stop', 'tools', 'tool_choice', 'n', 'user', 'parallel_tool_calls'}
    unsupported = set(payload) - allowed
    if unsupported:
        raise ValueError('Unsupported Claude route request fields: ' + ', '.join(sorted(unsupported)))
    if payload.get('n', 1) != 1:
        raise ValueError('Claude routes support only n=1')
    system, messages = [], []
    def append(role, blocks):
        if not blocks:
            return
        if messages and messages[-1]['role'] == role:
            messages[-1]['content'].extend(blocks)
        else:
            messages.append({'role': role, 'content': blocks})
    def content_blocks(content):
        if content is None:
            return []
        if isinstance(content, str):
            return [{'type': 'text', 'text': content}] if content else []
        if not isinstance(content, list):
            raise ValueError('Unsupported message content')
        out = []
        for part in content:
            if part.get('type') == 'text' and isinstance(part.get('text'), str):
                out.append({'type': 'text', 'text': part['text']})
            elif part.get('type') == 'image_url':
                url = part.get('image_url', {}).get('url', '')
                if url.startswith('data:') and ';base64,' in url:
                    media, data = url[5:].split(';base64,', 1)
                    out.append({'type': 'image', 'source': {'type': 'base64', 'media_type': media, 'data': data}})
                elif url.startswith(('https://', 'http://')):
                    out.append({'type': 'image', 'source': {'type': 'url', 'url': url}})
                else:
                    raise ValueError('Unsupported image URL')
            else:
                raise ValueError('Unsupported message content type')
        return out
    for msg in payload['messages']:
        if not isinstance(msg, dict):
            raise ValueError('Invalid message')
        role = msg.get('role')
        if role in ('system', 'developer'):
            blocks = content_blocks(msg.get('content'))
            if any(b['type'] != 'text' for b in blocks):
                raise ValueError('System messages must contain text')
            system.extend(blocks)
        elif role == 'tool':
            append('user', [{'type': 'tool_result', 'tool_use_id': msg.get('tool_call_id'), 'content': msg.get('content') or ''}])
        elif role in ('user', 'assistant'):
            blocks = content_blocks(msg.get('content'))
            for call in msg.get('tool_calls', []):
                if role != 'assistant' or call.get('type') != 'function':
                    raise ValueError('Unsupported tool call')
                try:
                    args = json.loads(call['function']['arguments'])
                    if not isinstance(args, dict):
                        raise ValueError('Tool arguments must be a JSON object')
                    blocks.append({'type': 'tool_use', 'id': call['id'], 'name': call['function']['name'], 'input': args})
                except (KeyError, TypeError, json.JSONDecodeError) as exc:
                    raise ValueError('Invalid tool call arguments') from exc
            append(role, blocks)
        else:
            raise ValueError('Unsupported message role')
    if not messages:
        raise ValueError('At least one user or assistant message is required')
    result = {'model': payload['model'], 'messages': messages, 'max_tokens': payload.get('max_completion_tokens') or payload.get('max_tokens') or 4096}
    if system:
        result['system'] = system
    for key in ('stream', 'temperature', 'top_p'):
        if key in payload:
            result[key] = payload[key]
    if payload.get('stop'):
        result['stop_sequences'] = [payload['stop']] if isinstance(payload['stop'], str) else payload['stop']
    if payload.get('tools'):
        result['tools'] = []
        for tool in payload['tools']:
            if tool.get('type') != 'function':
                raise ValueError('Only function tools are supported')
            fn = tool['function']
            result['tools'].append({'name': fn['name'], 'description': fn.get('description', ''), 'input_schema': fn.get('parameters') or {'type': 'object'}})
    choice = payload.get('tool_choice')
    if choice and choice != 'none':
        if choice == 'auto':
            result['tool_choice'] = {'type': 'auto'}
        elif choice == 'required':
            result['tool_choice'] = {'type': 'any'}
        elif isinstance(choice, dict) and choice.get('type') == 'function':
            result['tool_choice'] = {'type': 'tool', 'name': choice['function']['name']}
        else:
            raise ValueError('Unsupported tool choice')
        if payload.get('parallel_tool_calls') is False:
            result['tool_choice']['disable_parallel_tool_use'] = True
    elif choice == 'none':
        result.pop('tools', None)
    return result


def usage(value):
    i, o = value.get('input_tokens', 0), value.get('output_tokens', 0)
    return {'prompt_tokens': i, 'completion_tokens': o, 'total_tokens': i + o}


def finish(reason):
    return {'end_turn': 'stop', 'stop_sequence': 'stop', 'max_tokens': 'length', 'tool_use': 'tool_calls', 'refusal': 'content_filter'}.get(reason, 'stop')


def completion(data, model):
    blocks = data.get('content', [])
    texts = [b.get('text', '') for b in blocks if b.get('type') == 'text']
    tools = [{'id': b['id'], 'type': 'function', 'function': {'name': b['name'], 'arguments': json.dumps(b.get('input', {}), separators=(',', ':'))}} for b in blocks if b.get('type') == 'tool_use']
    msg = {'role': 'assistant', 'content': ''.join(texts) if texts else None}
    if tools:
        msg['tool_calls'] = tools
    return {'id': data.get('id', ''), 'object': 'chat.completion', 'created': int(time.time()), 'model': model, 'choices': [{'index': 0, 'message': msg, 'finish_reason': finish(data.get('stop_reason'))}], 'usage': usage(data.get('usage', {}))}


class StreamTranslator:
    def __init__(self, model, include_usage):
        self.model, self.include_usage, self.id, self.created = model, include_usage, '', int(time.time())
        self.input_tokens = self.output_tokens = 0
        self.tool_indices = {}

    def chunk(self, delta, reason=None, choices=True, usage_value=None):
        result = {'id': self.id, 'object': 'chat.completion.chunk', 'created': self.created, 'model': self.model, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': reason}] if choices else []}
        if usage_value is not None:
            result['usage'] = usage_value
        return b'data: ' + json.dumps(result, separators=(',', ':')).encode() + b'\n\n'

    def event(self, data):
        kind = data.get('type')
        if kind == 'message_start':
            msg = data.get('message', {})
            self.id = msg.get('id', '')
            self.input_tokens = msg.get('usage', {}).get('input_tokens', 0)
            return [self.chunk({'role': 'assistant', 'content': ''})]
        if kind == 'content_block_start':
            block = data.get('content_block', {})
            if block.get('type') == 'tool_use':
                idx = len(self.tool_indices)
                self.tool_indices[data['index']] = idx
                call = {'index': idx, 'id': block['id'], 'type': 'function', 'function': {'name': block['name'], 'arguments': ''}}
                return [self.chunk({'tool_calls': [call]})]
        if kind == 'content_block_delta':
            delta = data.get('delta', {})
            if delta.get('type') == 'text_delta':
                return [self.chunk({'content': delta.get('text', '')})]
            if delta.get('type') == 'input_json_delta' and data.get('index') in self.tool_indices:
                return [self.chunk({'tool_calls': [{'index': self.tool_indices[data['index']], 'function': {'arguments': delta.get('partial_json', '')}}]})]
        if kind == 'message_delta':
            self.output_tokens = data.get('usage', {}).get('output_tokens', self.output_tokens)
            return [self.chunk({}, finish(data.get('delta', {}).get('stop_reason')))]
        if kind == 'message_stop':
            result = []
            if self.include_usage:
                result.append(self.chunk({}, choices=False, usage_value=usage({'input_tokens': self.input_tokens, 'output_tokens': self.output_tokens})))
            return result + [b'data: [DONE]\n\n']
        if kind == 'error':
            return [b'data: ' + json.dumps({'error': data.get('error', {})}).encode() + b'\n\n']
        return []
