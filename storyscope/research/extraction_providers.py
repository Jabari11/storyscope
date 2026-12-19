"""Provider-independent, offline request preparation and recorded-response parsing.

There is deliberately no subprocess or network launcher in this module. Live
execution requires a reviewed pilot and a subsequent explicitly enabled adapter.
"""

from dataclasses import dataclass, field
import json
import re

from storyscope.research.artifacts import ArtifactError


PROVIDERS = {'mock', 'manual', 'gemini_api', 'codex_cli', 'claude_cli'}


def expected_codex_notice(item):
    """Pinned CLI emits these startup notices using its `error` item type.

    Neither is a tool operation or a failed model turn. Unknown errors continue
    to fail closed; callers must still require turn.completed and a final answer.
    """
    if item.get('type')!='error':return False
    message=item.get('message','')
    return (message.startswith('Under-development features enabled: skip_host_skill_discovery. Under-development features are incomplete') or
            message=='Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; enable `features.code_mode_host` and install `codex-code-mode-host`.')


def subscription_environment(provider, environment):
    """Validate a future child environment without copying secret values to logs.

    Fail on credential/routing overrides rather than silently changing the user's
    authentication. A launcher must additionally inspect managed configuration.
    """
    if provider not in {'codex_cli','claude_cli'}:
        raise ArtifactError('Subscription environment checks apply only to CLI providers')
    prefixes = ('OPENAI_','ANTHROPIC_','CLAUDE_CODE_USE_','CODEX_API_')
    blocked = sorted(key for key,value in environment.items() if value and
                     (key.upper().startswith(prefixes) or key.upper() in
                      {'AZURE_OPENAI_API_KEY','CODEX_AUTH_TOKEN','CLAUDE_CODE_OAUTH_TOKEN','CLAUDE_CODE_API_KEY_HELPER'}))
    if blocked:
        raise ArtifactError('Subscription-only execution rejects credential/routing overrides: '+', '.join(blocked))
    return dict(environment)


def observe_subscription_auth(provider, status):
    """Whitelist non-secret observations; never retain account/email/credentials."""
    if provider == 'codex_cli':
        if 'logged in using chatgpt' not in str(status).casefold():
            raise ArtifactError('Codex ChatGPT subscription authentication is not established')
        return {'auth_mode_observed':'chatgpt_subscription','billing_mode_observed':'subscription; extra usage settings not observable here'}
    if provider == 'claude_cli':
        value = json.loads(status) if isinstance(status,str) else status
        if not value.get('loggedIn') or value.get('authMethod') != 'claude.ai':
            raise ArtifactError('Claude subscription authentication is not established')
        return {'auth_mode_observed':'claude_subscription','billing_mode_observed':'subscription; extra usage settings not observable here'}
    raise ArtifactError('Unknown subscription provider')


@dataclass
class Response:
    text: str
    raw: bytes
    metadata: dict = field(default_factory=dict)


class DeferredRequest(Exception):
    def __init__(self, message, retry_after=60):
        super().__init__(message)
        self.retry_after = max(1, float(retry_after))


def validate_config(config):
    allowed = {'id','provider','model','auth_mode','reasoning','temperature','seed','max_output_tokens',
               'prompt_policy','provider_version','input_usd_per_million','output_usd_per_million'}
    if not isinstance(config, dict) or set(config)-allowed:
        raise ArtifactError('Unknown extraction configuration fields')
    required = {'id','provider','model','auth_mode','prompt_policy','max_output_tokens'}
    if required-set(config) or config['provider'] not in PROVIDERS:
        raise ArtifactError('Incomplete/unknown provider configuration')
    if config['prompt_policy'] != 'upstream-ten-dimensions-v1':
        raise ArtifactError('Only untouched upstream prompts are implemented; experimental prompts need a new policy')
    expected = {'mock':{'offline'},'manual':{'offline'},'gemini_api':{'free_tier','paid_api'},
                'codex_cli':{'chatgpt_subscription'},'claude_cli':{'claude_subscription'}}
    if config['auth_mode'] not in expected[config['provider']]:
        raise ArtifactError('Provider/authentication mode mismatch; no authentication fallback is permitted')
    if not isinstance(config['model'], str) or not re.fullmatch(r'[A-Za-z0-9_.:/-]+',config['model']):
        raise ArtifactError('Explicit model identity is required')
    if not isinstance(config['id'], str) or not config['id'].strip():
        raise ArtifactError('Configuration needs a separately identified name')
    if type(config['max_output_tokens']) is not int or not 1 <= config['max_output_tokens'] <= 65536:
        raise ArtifactError('Invalid output token limit')
    if any(key in config and (type(config[key]) not in (int,float) or not 0 <= config[key] < 1000)
           for key in ('input_usd_per_million','output_usd_per_million','temperature')):
        raise ArtifactError('Invalid numerical generation/pricing setting')
    if config.get('seed') is not None and type(config['seed']) is not int:
        raise ArtifactError('Seed must be an integer or null')
    if config.get('reasoning') is not None and config['reasoning'] not in {'minimal','low','medium','high','xhigh','max'}:
        raise ArtifactError('Unknown reasoning setting')
    if config['provider'] in {'codex_cli','claude_cli'} and any(config.get(k) is not None for k in ('seed','temperature')):
        raise ArtifactError('CLI seed/temperature controls are unsupported; do not silently ignore them')
    return dict(config)


def prepare_transport(config, schema):
    """Only a prose prompt and shape schema cross the extraction boundary.

    Templates use opaque paths in an empty, per-request temporary directory.
    No source labels, vectors, scores, manuscript paths or repository files.
    Commands are argument arrays, never shell command strings; prompt is stdin.
    """
    config = validate_config(config)
    provider = config['provider']
    base = dict(provider=provider, requested_model=config['model'], auth_mode_requested=config['auth_mode'],
                auth_mode_observed='not_observed_offline', billing_mode_observed='not_observed_offline',
                live_execution_enabled=False, prompt_transport='stdin' if provider.endswith('_cli') else 'request_body',
                isolation='new independent request; no resume/session reuse',
                max_output_tokens_requested=config['max_output_tokens'], reasoning_requested=config.get('reasoning'),
                model_version_observed=None, token_usage_observed=None, automatic_fallback=False)
    if provider == 'gemini_api':
        body = {'contents':[{'role':'user','parts':[{'text':'<rendered-prompt-only>'}]}],
                'generationConfig':{'responseMimeType':'application/json', 'maxOutputTokens':config['max_output_tokens']}}
        for key in ('temperature','seed'):
            if config.get(key) is not None:
                body['generationConfig'][key] = config[key]
        if config.get('reasoning') is not None:
            body['generationConfig']['thinkingConfig'] = {'thinkingLevel':config['reasoning']}
        base.update(endpoint=f'https://generativelanguage.googleapis.com/v1beta/models/{config["model"]}:generateContent',
                    http_method='POST', api_key_environment='GEMINI_API_KEY', request_template=body,
                    schema_policy='JSON mode; local shape/label validation, no changed response enums',
                    preflight_required=['Confirm model availability via official API after approval',
                                        'Confirm project billing/free-tier status manually; key does not prove a free tier',
                                        'Reject custom endpoint, Vertex redirection and automatic paid fallback'])
    elif provider == 'codex_cli':
        argv = ['codex','exec','--ignore-user-config','--ignore-rules','--ephemeral','--skip-git-repo-check',
                '--sandbox','read-only','--json','--model',config['model'],
                '--output-schema','response.schema.json','--output-last-message','response.json',
                '-c','forced_login_method="chatgpt"','-c','model_provider="openai"',
                '-c','features.shell_tool=false','-c','web_search="disabled"',
                '-c','model_instructions_file="instructions.txt"','-c','project_doc_max_bytes=0']
        if config.get('reasoning'):
            argv += ['-c',f'model_reasoning_effort="{config["reasoning"]}"']
        base.update(argv_template=argv+['-'], cwd='new empty temporary directory outside repository',
                    files={'response.schema.json':schema,'instructions.txt':'Return only the requested literary feature JSON. Use no tools.'},
                    preflight_required=['Require codex login status to report ChatGPT authentication',
                                        'Reject API credentials/custom endpoints in child environment',
                                        'Verify effective tool/MCP/plugin/skill configuration is empty for installed version',
                                        'Reject any tool execution event; flag run contaminated',
                                        'Resolve native executable or node launcher; never pass prose through a .cmd shell'],
                    unsupported_controls=['hard output-token cap is not exposed by codex exec; subscription quota may vary'])
        if config['id']=='experimental-codex-plus-low-v2':
            from pathlib import Path
            from storyscope.research.codex_pilot import command,NEUTRAL_INSTRUCTIONS
            base['argv_template']=command('codex.exe',config,Path('<isolated-request-directory>'))
            base['files']={'response.schema.json':schema,'instructions.txt':NEUTRAL_INSTRUCTIONS}
            base['preflight_required'] += ['Verify Plus, ordinary included usage, no paid credits and allowance reserve before every invocation',
                                          'Enforce the recorded global pilot invocation and observed-usage budgets']
    elif provider == 'claude_cli':
        argv = ['claude','-p','--safe-mode','--restricted','--tools','', '--disallowedTools','mcp__*',
                '--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--setting-sources','',
                '--no-session-persistence','--disable-slash-commands','--permission-mode','dontAsk',
                '--output-format','json','--json-schema',json.dumps(schema,separators=(',',':')),
                '--system-prompt','Return only the requested literary feature JSON. Use no tools.', '--model',config['model']]
        if config.get('reasoning'):
            argv += ['--effort', config['reasoning']]
        base.update(argv_template=argv, cwd='new empty temporary directory outside repository',
                    preflight_required=['Require claude auth status authMethod=claude.ai; reject API-key/helper/third-party modes',
                                        'Reject API credentials, provider-routing variables and API-key helpers',
                                        'Inspect managed policies/hooks; safe-mode does not suppress all managed hooks',
                                        'Do not use --bare: it disables OAuth/subscription authentication',
                                        'Stop on quota exhaustion; never configure fallback-model or extra paid usage'],
                    unsupported_controls=['hard output-token cap not enforced by this offline CLI plan'])
    else:
        base.update(offline=True, fixture=provider=='mock')
    return base


def parse_recording(provider, raw):
    """Retain full original envelope even when parsing fails in the caller."""
    text = raw.decode('utf-8')
    if provider in {'mock','manual'}:
        return Response(text, raw, {'auth_mode_observed':'offline','billing_mode_observed':'offline',
                                    'token_usage_observed':None})
    if provider == 'gemini_api':
        obj = json.loads(text)
        candidates = obj.get('candidates',[])
        if len(candidates) != 1 or candidates[0].get('finishReason') != 'STOP':
            raise ArtifactError('Missing/blocked/incomplete Gemini response')
        parts = candidates[0]['content']['parts']
        if any('functionCall' in part for part in parts):
            raise ArtifactError('Tool contamination in extraction recording')
        answer = ''.join(p['text'] for p in parts if 'text' in p and not p.get('thought'))
        return Response(answer,raw,{'token_usage_observed':obj.get('usageMetadata'),
                                   'model_version_observed':obj.get('modelVersion'),
                                   'auth_mode_observed':'unknown_recording','billing_mode_observed':'unknown_recording'})
    if provider == 'codex_cli':
        events = [json.loads(line) for line in text.splitlines() if line.strip()]
        completed = [e for e in events if e.get('type') == 'turn.completed']
        if len(completed) != 1 or any(e.get('type') in {'error','turn.failed'} for e in events):
            raise ArtifactError('Incomplete/failed Codex recording')
        if any(e.get('item',{}).get('type')=='error' and not expected_codex_notice(e['item']) for e in events):
            raise ArtifactError('Codex reported an error item; response was not accepted')
        for e in events:
            item = e.get('item',{})
            if item and item.get('type') not in {'agent_message','reasoning'} and not expected_codex_notice(item):
                raise ArtifactError('Tool/context contamination in Codex recording')
        messages = [e['item']['text'] for e in events if e.get('type') == 'item.completed' and e.get('item',{}).get('type') == 'agent_message']
        if not messages:
            raise ArtifactError('No final Codex message')
        return Response(messages[-1],raw,{'token_usage_observed':completed[0].get('usage'),
                                         'expected_startup_notices':sum(expected_codex_notice(e.get('item',{})) for e in events),
                                         'auth_mode_observed':'unknown_recording','billing_mode_observed':'unknown_recording'})
    if provider == 'claude_cli':
        obj = json.loads(text)
        if obj.get('is_error') or obj.get('subtype') != 'success' or obj.get('num_turns',1) != 1:
            raise ArtifactError('Incomplete/failed or multi-turn Claude recording')
        answer = json.dumps(obj['structured_output']) if 'structured_output' in obj else obj['result']
        return Response(answer,raw,{'token_usage_observed':obj.get('usage'), 'model_usage_observed':obj.get('modelUsage'),
                                   'reported_api_equivalent_cost_usd':obj.get('total_cost_usd'),
                                   'auth_mode_observed':'unknown_recording','billing_mode_observed':'unknown_recording'})
    raise ArtifactError('Unknown recorded-response provider')


def execute_live(*args, **kwargs):
    raise ArtifactError('Live extraction is disabled. Pilot configuration, text sharing, isolation preflight and budget require approval first.')
