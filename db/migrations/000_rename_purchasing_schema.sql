-- Databases made before the mock purchasing system was called MockERP keep it in a schema with
-- another name. Rename that schema in place (data, keys and grants stay) and update the graph node
-- name stored with past runs. Runs before 002, does nothing on a new or already renamed database.
DO $$
DECLARE
    old_schemas text[];
    old_node    text;
    new_node    constant text := 'attach_to_mockerp';
BEGIN
    IF to_regnamespace('mockerp') IS NOT NULL THEN
        RETURN;
    END IF;

    -- The old schema is recognised by its tables.
    SELECT array_agg(n.nspname::text) INTO old_schemas
    FROM pg_namespace n
    WHERE (SELECT count(*) FROM pg_class c
           WHERE c.relnamespace = n.oid AND c.relkind = 'r'
             AND c.relname IN ('vendors', 'purchase_orders', 'po_lines', 'receiving_reports',
                               'receiving_lines', 'vendor_invoice_history')) = 6;
    IF old_schemas IS NULL THEN
        RETURN;
    ELSIF cardinality(old_schemas) > 1 THEN
        RAISE EXCEPTION 'more than one purchasing schema found: %', old_schemas;
    END IF;

    EXECUTE format('ALTER SCHEMA %I RENAME TO mockerp', old_schemas[1]);
    old_node := 'attach_to_' || old_schemas[1];

    IF to_regclass('agent.tool_calls') IS NOT NULL THEN
        UPDATE agent.tool_calls SET node = new_node WHERE node = old_node;
    END IF;
    IF to_regclass('agent.audit_log') IS NOT NULL THEN
        UPDATE agent.audit_log SET action = 'NODE_' || new_node WHERE action = 'NODE_' || old_node;
    END IF;
    IF to_regclass('langgraph.checkpoints') IS NOT NULL THEN
        UPDATE langgraph.checkpoints
        SET checkpoint = replace(checkpoint::text, old_node, new_node)::jsonb,
            metadata = replace(metadata::text, old_node, new_node)::jsonb
        WHERE strpos(checkpoint::text, old_node) > 0 OR strpos(metadata::text, old_node) > 0;
        UPDATE langgraph.checkpoint_blobs SET channel = replace(channel, old_node, new_node)
        WHERE strpos(channel, old_node) > 0;
        UPDATE langgraph.checkpoint_writes SET channel = replace(channel, old_node, new_node)
        WHERE strpos(channel, old_node) > 0;
    END IF;
END
$$;
