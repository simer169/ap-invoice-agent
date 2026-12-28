-- Every tool call the invoice graph makes (written by ap_agent.graph.tool_log), for the UI.
-- Values are redacted and shortened before they get here. Safe to run twice.

CREATE TABLE IF NOT EXISTS agent.tool_calls (
    id          uuid PRIMARY KEY,  -- made by the app, so a repeated insert is a no-op
    thread_id   text NOT NULL,
    node        text NOT NULL,
    tool        text NOT NULL,
    input       jsonb,
    output      jsonb,
    status      text NOT NULL CHECK (status IN ('ok', 'error')),
    error       text,
    duration_ms integer NOT NULL,
    started_at  timestamptz NOT NULL
);
-- One thread's calls, in order.
CREATE INDEX IF NOT EXISTS tool_calls_thread_idx ON agent.tool_calls (thread_id, started_at);
