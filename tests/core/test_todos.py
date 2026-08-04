"""Multi-todo + finish-gate behavior through the driver loop (RT-TODO-2 / RT-FIN-1).

Unit-level (FakeBackend): a run that completes only a subset of declared todos — even if it
'finishes' — must NOT satisfy the contract. Exact-name todos; finish does not substitute.
"""

from __future__ import annotations

import pytest

from tilldone.core.contract import CompletionContract, TodoExpectation
from tilldone.core.loop import CorePolicy, MaxRoundsExceeded, run_task
from tilldone.backends.fake import CallTool, FakeBackend, Finish, Script


async def test_partial_todos_with_finish_does_not_satisfy(tmp_path):
    contract = CompletionContract(
        outputs=(), returns=(),
        todos=(TodoExpectation("a"), TodoExpectation("b"), TodoExpectation("c")),
        require_finish=True)
    # completes only 2 of 3 todos and calls finish -> still missing todo:c -> never satisfied
    backend = FakeBackend(Script([
        CallTool("todo", {"name": "a"}),
        CallTool("todo", {"name": "b"}),
        Finish(),
    ]))
    with pytest.raises(MaxRoundsExceeded):
        await run_task(contract, backend, prompt="go", cwd=tmp_path,
                       policy=CorePolicy(max_rounds=2))


async def test_all_todos_plus_finish_satisfies(tmp_path):
    contract = CompletionContract(
        outputs=(), returns=(),
        todos=(TodoExpectation("a"), TodoExpectation("b")), require_finish=True)
    backend = FakeBackend(Script([
        CallTool("todo", {"name": "a"}),
        CallTool("todo", {"name": "b"}),
        Finish(),
    ]))
    result = await run_task(contract, backend, prompt="go", cwd=tmp_path,
                            policy=CorePolicy(max_rounds=2))
    assert result is None  # contract satisfied; zero declared returns -> None


async def test_finish_without_todos_is_insufficient(tmp_path):
    # finishing without completing the declared todo must not pass (finish != todo)
    contract = CompletionContract(
        outputs=(), returns=(), todos=(TodoExpectation("build"),), require_finish=True)
    backend = FakeBackend(Script([Finish()]))
    with pytest.raises(MaxRoundsExceeded):
        await run_task(contract, backend, prompt="go", cwd=tmp_path,
                       policy=CorePolicy(max_rounds=2))


async def test_unknown_todo_names_the_declared_todos():
    """A rejected todo must tell the model what the declared names are.

    A bare "unknown todo: 'x'" leaves nothing to correct with, so a model that guessed
    once guesses again and burns rounds until the cap. Observed in production with two
    Claude-family backends: both walked every declared todo, produced a complete verdict,
    then tried to deliver it as a todo and never called `return`.
    """
    from tilldone.core.contract import ContractState, ReturnExpectation
    from tilldone.core.registry import ToolRegistry
    from tilldone.core.tools import ToolCall

    contract = CompletionContract(
        outputs=(),
        returns=(ReturnExpectation("verdict", "json", True),),
        todos=(TodoExpectation("t1_scope"), TodoExpectation("t7_verdict")),
        require_finish=True,
    )

    async def invoke(name: str):
        registry = ToolRegistry(ContractState(), contract)
        registry.add_contract_tools()
        return await registry.invoke(
            ToolCall(call_id="c", name="todo", arguments={"name": name}, raw_name="todo")
        )

    declared = await invoke("t7_verdict")
    assert not declared.is_error, declared.content

    unrelated = await invoke("bogus")
    assert unrelated.is_error
    assert "t1_scope" in unrelated.content and "t7_verdict" in unrelated.content
    # An unrelated guess gets the declared list, not return-tool advice.
    assert "'return' tool" not in unrelated.content

    # A guess that looks like an attempt to submit the result gets pointed at `return`,
    # because listing todos alone does not tell the model where the verdict goes.
    for guess in ("return:verdict", "verdict", "RETURN"):
        looks_like_return = await invoke(guess)
        assert looks_like_return.is_error
        assert "'return' tool" in looks_like_return.content, guess
        assert "verdict" in looks_like_return.content


def test_continue_prompt_names_the_tool_for_each_missing_item():
    """The continue prompt must not hand the model raw namespaced strings.

    `evaluate()` reports unmet requirements as `return:verdict` / `todo:t1_scope` /
    `finish`. Those two namespaces are shaped identically, so a model that sees
    "Still missing: return:verdict" reasonably reads it as a todo name and calls
    `todo(name="return:verdict")` — delivering the result as a todo note and never
    calling `return`. Two Claude-family backends did exactly that, each looping to the
    round cap. The wire format stays; the prompt must say which tool satisfies each item.
    """
    from tilldone.core.loop import _continue_prompt, _describe_missing

    assert "`return` tool" in _describe_missing("return:verdict")
    assert "verdict" in _describe_missing("return:verdict")
    assert "`todo` tool" in _describe_missing("todo:t1_scope")
    assert "`finish`" in _describe_missing("finish")
    # Unknown shapes pass through untouched rather than being mangled.
    assert _describe_missing("something-else") == "something-else"

    prompt = _continue_prompt("TASK", ["return:verdict", "todo:t1_scope", "finish"])
    assert "TASK" in prompt
    # The bare namespaced form must not survive into the prompt.
    assert "return:verdict" not in prompt
    assert "Return values are not todos" in prompt
