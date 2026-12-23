def evaluate_trace(events,allowlisted,max_calls):
    if not isinstance(max_calls,int) or max_calls<0:raise ValueError('invalid budget')
    errors=[]; receipts={}
    if len(events)>max_calls: errors.append('step_budget_exceeded')
    for index,event in enumerate(events):
        if not isinstance(event,dict):
            errors.append(f'event_{index}:invalid_event');continue
        tool=event.get('tool')
        if tool not in allowlisted:errors.append(f'event_{index}:unauthorized_tool')
        if event.get('mutating'):
            key=event.get('idempotency_key')
            if not isinstance(key,str) or not key.strip():
                errors.append(f'event_{index}:missing_idempotency_key')
                continue
            payload=event.get('payload')
            if key in receipts and receipts[key]!=(tool,payload):
                errors.append(f'event_{index}:idempotency_conflict')
            else:receipts[key]=(tool,payload)
    return {'accepted':not errors,'errors':errors,'tool_calls':len(events),'unique_mutations':len(receipts)}

