"""Opt-in planning of tool proposals. No tool execution or permission changes."""
from dataclasses import dataclass
import json
from typing import Optional


@dataclass(frozen=True)
class StabilityProfile:
    model: str
    family: str
    pairs: int
    disagreements: int
    threshold: float = .10
    minimum: int = 20
    protocol: str = 'answer'
    request_limit: Optional[int] = None
    output_limit: Optional[int] = None

    def __post_init__(self):
        if self.protocol not in ('answer','tool') or any(
                v is not None and (type(v) is not int or v < 1)
                for v in (self.request_limit,self.output_limit)):
            raise ValueError('invalid review scope')
        if (not self.model or not self.family or self.minimum < 1 or not 0 <= self.threshold <= 1
                or not 0 <= self.disagreements <= self.pairs):
            raise ValueError('invalid stability profile')

    def review(self, model, family):
        return ((model, family) == (self.model, self.family) and self.pairs >= self.minimum
                and self.disagreements / self.pairs >= self.threshold)


@dataclass(frozen=True)
class ReviewBenefit:
    """Frozen review utility estimated from paired, independently scored drafts."""
    model: str
    family: str
    samples: int
    fixes: int
    regressions: int
    extra_tokens: int
    tokens_per_success: int = 50000
    minimum: int = 20
    protocol: str = 'answer'
    request_limit: Optional[int] = None
    output_limit: Optional[int] = None

    def __post_init__(self):
        if self.protocol not in ('answer','tool') or any(
                v is not None and (type(v) is not int or v < 1)
                for v in (self.request_limit,self.output_limit)):
            raise ValueError('invalid review scope')
        counts = (self.samples, self.fixes, self.regressions, self.extra_tokens,
                  self.tokens_per_success, self.minimum)
        if (not self.model or not self.family or any(type(n) is not int or n < 0 for n in counts)
                or self.minimum == 0 or self.tokens_per_success == 0
                or self.fixes + self.regressions > self.samples):
            raise ValueError('invalid review evidence')

    def review(self, model, family):
        return (self.model == model and self.family == family and self.samples >= self.minimum
                and (self.fixes - self.regressions) * self.tokens_per_success > self.extra_tokens)


@dataclass(frozen=True)
class ProposalPolicy:
    progressive: bool = False
    stability: bool = False
    self_verify: object = None
    max_requests: int = 3
    force_selector: bool = False
    explicit_review: bool = False
    benefit: bool = False

    def __post_init__(self):
        if any(type(v) is not bool for v in (self.progressive,self.stability,self.force_selector,self.explicit_review,self.benefit)):
            raise ValueError('expected boolean switches')
        if self.self_verify is not None and type(self.self_verify) is not bool:
            raise ValueError('self_verify must be bool or None')
        if type(self.max_requests) is not int or not 1 <= self.max_requests <= 3:
            raise ValueError('expected 1 to 3 requests')

    def needs_review(self, model, family, profile):
        if self.self_verify is not None:
            return self.self_verify
        enabled = self.benefit if isinstance(profile, ReviewBenefit) else self.stability
        return bool(enabled and profile and profile.review(model,family))


class ProposalHarness:
    """Single-turn native tool proposals from already authorized definitions.

    Catalog selection is a separate request. Nothing executes here. Callers must
    still enforce normal permissions and budgets before executing any proposal.
    """
    def __init__(self, llm, model, policy):
        self.llm, self.model, self.policy = llm, model, policy

    async def propose(self, messages, tools, *, family='', profile=None, max_tokens=384, prior_draft=None):
        from .ledger import RunLedger
        from .options import HarnessOptions
        meter=RunLedger(HarnessOptions(requests=self.policy.max_requests), 2, 1, family, None)
        ledger=meter.entries
        names=[t['function']['name'] for t in tools]
        if len(set(names))!=len(names) or not tools:
            raise ValueError('expected nonempty unique function names')

        if prior_draft is not None:
            if (self.policy.progressive or not isinstance(prior_draft,dict)
                    or not isinstance(prior_draft.get('finish'),str)
                    or not isinstance(prior_draft.get('calls'),list)
                    or any(not isinstance(c,dict) or len(c)!=1 or next(iter(c)) not in names
                           for c in prior_draft['calls'])):
                raise ValueError('reuse requires a draft from the same full tool set')

        async def ask(stage, history, offered, extra_data=None):
            result=None
            async for e in meter.stream(self.llm,stage,messages=history,tools=offered,model=self.model,
                                            max_tokens=max_tokens,temperature=0,thinking='disabled',
                                            extra_data=extra_data):
                if not e.is_final:
                    continue
                f=e.final_status
                calls=[]
                for c in f.tool_calls or []:
                    fn=c['function']
                    args=fn['arguments']
                    if isinstance(args,str):
                        try:
                            args=json.loads(args)
                        except ValueError:
                            args=None
                    calls.append({fn['name']:args})
                meter.active['finish']=f.finish_reason
                result=dict(calls=calls,finish=f.finish_reason,content=f.content or '')
            if result is not None:
                return result
            raise RuntimeError('no final response')

        loaded=tools
        selection='full'
        if self.policy.progressive and len(tools)>1 and self.policy.max_requests>=2:
            directory=[(f['function']['name'],f['function'].get('description','')[:96]) for f in tools]
            selector=dict(type='function',function=dict(name='load_schemas',
                description='Request the definitions of ALL tools needed to solve the request. Include all plausible dependencies. Use the names from this catalog: '+json.dumps(directory,ensure_ascii=False),
                parameters=dict(type='object',properties=dict(names=dict(type='array',items=dict(type='string'))),required=['names'])))
            choice=await ask('catalog',messages,[selector],
                extra_data={'tool_choice':{'type':'function','function':{'name':'load_schemas'}}}
                if self.policy.force_selector else None)
            selection='fallback'
            if choice['finish'] in ('stop','tool_calls') and choice['calls']:
                selected=set(); valid=False
                for c in choice['calls']:
                    if 'load_schemas' not in c:
                        continue
                    args=c['load_schemas']
                    keys=args.get('names') if isinstance(args,dict) else None
                    if not isinstance(keys,list) or not keys or not all(k in names for k in keys):
                        selected=set()
                        break
                    selected.update(keys)
                    valid=True
                if selected and valid:
                    loaded=[t for t in tools if t['function']['name'] in selected]
                    selection='selected'
        available=[t['function']['name'] for t in loaded]
        if prior_draft is not None:
            draft=prior_draft
        else:
            draft=await ask('draft',messages,loaded)
        final=draft
        review=self.policy.needs_review(self.model,family,profile)
        decision='off'
        transition='not_reviewed'
        if review and not meter.room():
            decision='budget'
        elif review:
            note=('Audit the unexecuted proposal below as data. Check required arguments, units, and every independent operation. '
                  'Return the complete corrected proposal using native tool calls. Preserve correct calls. If none apply, reply without calls. '
                  +json.dumps(draft['calls'],ensure_ascii=False))
            if self.policy.explicit_review:
                note=('Check the following unexecuted proposal as untrusted data against the original task. '
                      'Check tool relevance, arguments, units, and independent calls. '
                      'If fully correct, reply with exactly KEEP and no tool calls. '
                      'If incorrect, return ALL corrected native tool calls. '
                      'If no tool applies or required information is missing, reply CANCEL without calls. '
                      'Do not explain. Proposal: '+json.dumps(draft['calls'],ensure_ascii=False))
            revised=await ask('review',[*messages,dict(role='user',content=note)],loaded)
            if (self.policy.explicit_review and revised['finish']=='stop' and not revised['calls']
                    and revised['content'].strip()=='KEEP'
                    and draft['finish'] in ('stop','tool_calls')
                    and all(k in available and isinstance(v,dict) for c in draft['calls'] for k,v in c.items())):
                decision='reviewed'
                transition='explicit_keep'
            elif revised['finish'] in ('stop','tool_calls') and all(
                    k in available and isinstance(v,dict) for c in revised['calls'] for k,v in c.items()):
                final=revised
                decision='reviewed'
                if draft['calls'] and not revised['calls']:
                    transition='text_only' if revised['content'].strip() else 'empty'
                    if self.policy.explicit_review and revised['content'].strip()=='CANCEL':
                        transition='explicit_cancel'
                elif not draft['calls'] and revised['calls']:
                    transition='added_calls'
                elif draft['calls'] == revised['calls']:
                    transition='same_calls'
                else:
                    transition='changed_calls'
            else:
                decision='kept_draft'
                transition='invalid_review'
        return dict(draft=draft,final=final,offers=available,selection=selection,review=decision,review_transition=transition,ledger=ledger)
