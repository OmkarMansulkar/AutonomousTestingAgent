Target: `{{target}}`

Import it in every test with exactly this line:

    {{import_line}}

The function under test:

{{source}}

Claims about what it is supposed to do. Each line gives the claim id, its kind, how strong its evidence is, and the statement; indented lines quote the evidence.

{{claims}}

Remaining gaps to target (focus on these when listed):

{{gaps}}

Tests already written in earlier passes (do not duplicate these):

{{existing_tests}}

The developer's note on expected behaviour:

{{developer_note}}

Write at most {{max_tests}} tests.
