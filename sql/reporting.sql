
SELECT
    f.finding_id,
    f.engagement_id,
    f.asset_id,
    f.title,
    f.description,
    a.asset_name,
    f.snapshot_at,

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
    (f.snapshot_at - f.detected_at) AS finding_age_days

FROM findings AS f

INNER JOIN assets AS a
    ON f.asset_id = a.asset_id
    AND f.engagement_id = a.engagement_id

WHERE f.engagement_id = :engagement_id

ORDER BY f.finding_id;
