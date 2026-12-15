
SELECT
    -- Metadata (not model features)
    f.finding_id,
    f.engagement_id,
    f.asset_id,
    e.client_id,
    e.started_at,
    e.completed_at,
    f.detected_at,
    f.snapshot_at,
    t.reviewed_at,

    -- 18 candidate input features
    f.cvss_base_score,
    f.cvss_version,
    f.cwe_id,
    f.initial_severity,
    a.asset_criticality,
    a.asset_type,
    a.asset_environment,
    a.internet_facing::INTEGER AS internet_facing,
    a.sensitive_data_present::INTEGER AS sensitive_data_present,
    f.authentication_required::INTEGER AS authentication_required,
    f.exploitability_score,
    f.compensating_controls::INTEGER AS compensating_controls,
    f.evidence_quality,
    f.detection_source,
    f.suspected_duplicate_count,
    f.affected_component_count,
    f.known_exploitation::INTEGER AS known_exploitation,
    (f.snapshot_at - f.detected_at) AS finding_age_days,

    -- Supervised learning targets
    t.final_priority,
    t.review_required::INTEGER AS review_required

FROM findings AS f

INNER JOIN assets AS a
    ON f.asset_id = a.asset_id
    AND f.engagement_id = a.engagement_id

INNER JOIN engagements AS e
    ON f.engagement_id = e.engagement_id

INNER JOIN triage_decisions AS t
    ON f.finding_id = t.finding_id

ORDER BY
    e.started_at,
    f.engagement_id,
    f.finding_id;
