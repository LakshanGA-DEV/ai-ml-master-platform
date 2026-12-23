def example_trace():
    return [
        {'tool':'lookup','mutating':False,'idempotency_key':None,'payload':'topic:D021','status':'ok'},
        {'tool':'create_note','mutating':True,'idempotency_key':'k-001','payload':'read:D021','status':'timeout'},
        {'tool':'create_note','mutating':True,'idempotency_key':'k-001','payload':'read:D021','status':'ok'},
    ]

