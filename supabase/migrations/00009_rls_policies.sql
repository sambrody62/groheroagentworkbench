-- Row Level Security policies (prepared for future multi-tenant)
-- Currently permissive, structured for future tenant isolation

-- Enable RLS on all tables
ALTER TABLE agent_templates ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE golden_scenarios ENABLE ROW LEVEL SECURITY;
ALTER TABLE atomic_findings ENABLE ROW LEVEL SECURITY;
ALTER TABLE synthesized_insights ENABLE ROW LEVEL SECURITY;
ALTER TABLE tool_executions ENABLE ROW LEVEL SECURITY;

-- ============================================================================
-- Permissive policies for authenticated users (MVP)
-- These will be replaced with tenant-specific policies when multi-tenant is added
-- ============================================================================

-- agent_templates
CREATE POLICY "Allow all for authenticated" ON agent_templates
    FOR ALL TO authenticated USING (true) WITH CHECK (true);

CREATE POLICY "Service role full access" ON agent_templates
    FOR ALL TO service_role USING (true) WITH CHECK (true);

-- agent_runs
CREATE POLICY "Allow all for authenticated" ON agent_runs
    FOR ALL TO authenticated USING (true) WITH CHECK (true);

CREATE POLICY "Service role full access" ON agent_runs
    FOR ALL TO service_role USING (true) WITH CHECK (true);

-- golden_scenarios
CREATE POLICY "Allow all for authenticated" ON golden_scenarios
    FOR ALL TO authenticated USING (true) WITH CHECK (true);

CREATE POLICY "Service role full access" ON golden_scenarios
    FOR ALL TO service_role USING (true) WITH CHECK (true);

-- atomic_findings
CREATE POLICY "Allow all for authenticated" ON atomic_findings
    FOR ALL TO authenticated USING (true) WITH CHECK (true);

CREATE POLICY "Service role full access" ON atomic_findings
    FOR ALL TO service_role USING (true) WITH CHECK (true);

-- synthesized_insights
CREATE POLICY "Allow all for authenticated" ON synthesized_insights
    FOR ALL TO authenticated USING (true) WITH CHECK (true);

CREATE POLICY "Service role full access" ON synthesized_insights
    FOR ALL TO service_role USING (true) WITH CHECK (true);

-- tool_executions
CREATE POLICY "Allow all for authenticated" ON tool_executions
    FOR ALL TO authenticated USING (true) WITH CHECK (true);

CREATE POLICY "Service role full access" ON tool_executions
    FOR ALL TO service_role USING (true) WITH CHECK (true);

-- ============================================================================
-- Comments
-- ============================================================================
COMMENT ON TABLE agent_templates IS 'RLS enabled - currently permissive, ready for tenant isolation';
COMMENT ON TABLE agent_runs IS 'RLS enabled - currently permissive, ready for tenant isolation';
COMMENT ON TABLE golden_scenarios IS 'RLS enabled - currently permissive, ready for tenant isolation';
COMMENT ON TABLE atomic_findings IS 'RLS enabled - currently permissive, ready for tenant isolation';
COMMENT ON TABLE synthesized_insights IS 'RLS enabled - currently permissive, ready for tenant isolation';
COMMENT ON TABLE tool_executions IS 'RLS enabled - currently permissive, ready for tenant isolation';
