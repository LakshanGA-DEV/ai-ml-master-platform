def run(plan,tools,max_steps=3,approvals=()):
    if type(max_steps) is not int or max_steps<0:raise ValueError('invalid budget')
    approvals=set(approvals)
    events=[]
    for i,item in enumerate(plan):
        if i>=max_steps:
            events.append({'status':'budget_exhausted'})
            return {'status':'budget_exhausted','events':events}
        if not isinstance(item,dict) or set(item)!={'tool','args'}:
            events.append({'status':'invalid_call'})
            return {'status':'rejected','events':events}
        name=item['tool'];args=item['args']
        if not isinstance(name,str) or name not in tools or not isinstance(args,dict) or set(args)!={'query'} or not isinstance(args['query'],str) or not args['query'].strip():
            events.append({'status':'invalid_call'})
            return {'status':'rejected','events':events}
        fn,is_write=tools[name]
        if is_write and name not in approvals:
            events.append({'status':'approval_required','tool':name})
            return {'status':'rejected','events':events}
        try:
            result=fn(args['query'])
        except Exception:
            events.append({'status':'tool_failed','tool':name})
            return {'status':'tool_failed','events':events}
        events.append({'status':'ok','tool':name,'result':result})
    return {'status':'completed','events':events}
