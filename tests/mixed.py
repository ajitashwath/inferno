from inferno.engine import Engine


def check_mixed_pages(model, prefix, prompts):
    engine = Engine(model, pages=24, page_size=16, batch=4, chunk=32)
    warm = engine.submit(prefix + "Where is Rome?", 1)
    while not warm.done:
        engine.step()
    jobs = [engine.submit(prompt, 8) for prompt in prompts]
    engine.step()
    assert len(engine.active) == 4
    assert jobs[2].table[0] == jobs[3].table[0]
    assert engine.cache.refs[jobs[2].table[0]] == 2
    print("Prompt lengths", [len(job.prompt) for job in jobs])
    print(
        "Shared tokens",
        engine.cache.hits,
        "Physical pages",
        sum(bool(n) for n in engine.cache.refs),
    )
    while engine.active:
        engine.step()
    assert not any(engine.cache.refs)
    assert len(engine.cache.idle) == engine.cache.count
    print("Released pages", len(engine.cache.idle))
    del engine
    for prompt, job in zip(prompts, jobs):
        solo = Engine(model, pages=12)
        expected = solo.submit(prompt, 8)
        while not expected.done:
            solo.step()
        assert job.output == expected.output
        del solo
    print("Matching generated tokens", sum(len(job.output) for job in jobs))
