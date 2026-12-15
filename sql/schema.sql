
-- 1. Client organisations

CREATE TABLE IF NOT EXISTS clients (
    client_id VARCHAR(20) PRIMARY KEY,
    client_name VARCHAR(150) NOT NULL,
    industry VARCHAR(50) NOT NULL,
    organisation_size VARCHAR(20) NOT NULL
);


-- 2. Security assessment engagements

CREATE TABLE IF NOT EXISTS engagements (
    engagement_id VARCHAR(20) PRIMARY KEY,
    client_id VARCHAR(20) NOT NULL
        REFERENCES clients(client_id),
    engagement_type VARCHAR(50) NOT NULL,
    started_at DATE NOT NULL,
    completed_at DATE NOT NULL,

    CHECK (completed_at >= started_at)
);


-- 3. Assessed assets

CREATE TABLE IF NOT EXISTS assets (
    asset_id VARCHAR(20) PRIMARY KEY,
    engagement_id VARCHAR(20) NOT NULL
        REFERENCES engagements(engagement_id),

    asset_name VARCHAR(150) NOT NULL,
    asset_type VARCHAR(50) NOT NULL,
    asset_environment VARCHAR(30) NOT NULL,

    asset_criticality SMALLINT NOT NULL
        CHECK (asset_criticality BETWEEN 1 AND 5),

    internet_facing BOOLEAN NOT NULL,
    sensitive_data_present BOOLEAN NOT NULL,

    UNIQUE (asset_id, engagement_id)
);


-- 4. Security findings

CREATE TABLE IF NOT EXISTS findings (
    finding_id VARCHAR(20) PRIMARY KEY,
    engagement_id VARCHAR(20) NOT NULL,
    asset_id VARCHAR(20) NOT NULL,

    title VARCHAR(200) NOT NULL,
    description TEXT NOT NULL,

    cve_id VARCHAR(30),
    cwe_id VARCHAR(20),
    cvss_version VARCHAR(10),

    cvss_base_score NUMERIC(3,1)
        CHECK (cvss_base_score BETWEEN 0 AND 10),

    initial_severity VARCHAR(20) NOT NULL
        CHECK (initial_severity IN (
            'Critical', 'High', 'Medium',
            'Low', 'Informational'
        )),

    authentication_required BOOLEAN NOT NULL,

    exploitability_score NUMERIC(4,2) NOT NULL
        CHECK (exploitability_score BETWEEN 0 AND 10),

    compensating_controls BOOLEAN NOT NULL,

    evidence_quality NUMERIC(4,3) NOT NULL
        CHECK (evidence_quality BETWEEN 0 AND 1),

    detection_source VARCHAR(30) NOT NULL,

    suspected_duplicate_count INTEGER NOT NULL
        CHECK (suspected_duplicate_count >= 0),

    affected_component_count INTEGER NOT NULL
        CHECK (affected_component_count >= 1),

    known_exploitation BOOLEAN,

    detected_at DATE NOT NULL,
    snapshot_at DATE NOT NULL,

    CHECK (snapshot_at >= detected_at),

    CHECK (
        (cvss_base_score IS NULL AND cvss_version IS NULL)
        OR
        (cvss_base_score IS NOT NULL AND cvss_version IS NOT NULL)
    ),

    FOREIGN KEY (asset_id, engagement_id)
        REFERENCES assets(asset_id, engagement_id)
);


-- 5. Historical consultant triage decisions

CREATE TABLE IF NOT EXISTS triage_decisions (
    finding_id VARCHAR(20) PRIMARY KEY
        REFERENCES findings(finding_id),

    final_priority SMALLINT NOT NULL
        CHECK (final_priority BETWEEN 0 AND 4),

    final_severity VARCHAR(20) NOT NULL
        CHECK (final_severity IN (
            'Critical', 'High', 'Medium',
            'Low', 'Informational'
        )),

    review_outcome VARCHAR(30) NOT NULL
        CHECK (review_outcome IN (
            'Confirmed',
            'False Positive',
            'Duplicate',
            'Incorrect Severity',
            'Mislabelled',
            'Low Value'
        )),

    review_required BOOLEAN GENERATED ALWAYS AS (
        review_outcome <> 'Confirmed'
    ) STORED,

    include_in_report BOOLEAN NOT NULL,
    consultant_id VARCHAR(20) NOT NULL,
    review_notes TEXT,
    reviewed_at DATE NOT NULL
);


-- 6. Model predictions

CREATE TABLE IF NOT EXISTS model_predictions (
    prediction_id BIGSERIAL PRIMARY KEY,

    finding_id VARCHAR(20) NOT NULL
        REFERENCES findings(finding_id),

    run_id UUID NOT NULL,
    model_version VARCHAR(50) NOT NULL,

    rule_based_score NUMERIC(5,3) NOT NULL
        CHECK (rule_based_score BETWEEN 0 AND 10),

    ml_ranking_score DOUBLE PRECISION,

    ranking_method VARCHAR(20) NOT NULL
        CHECK (ranking_method IN ('baseline', 'hybrid')),

    predicted_rank INTEGER NOT NULL
        CHECK (predicted_rank >= 1),

    review_probability DOUBLE PRECISION
        CHECK (review_probability BETWEEN 0 AND 1),

    review_flag BOOLEAN NOT NULL,

    predicted_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (finding_id, run_id)
);


-- Indexes

CREATE INDEX IF NOT EXISTS idx_engagements_client
    ON engagements(client_id);

CREATE INDEX IF NOT EXISTS idx_assets_engagement
    ON assets(engagement_id);

CREATE INDEX IF NOT EXISTS idx_findings_engagement
    ON findings(engagement_id);

CREATE INDEX IF NOT EXISTS idx_findings_asset
    ON findings(asset_id);

CREATE INDEX IF NOT EXISTS idx_findings_snapshot
    ON findings(snapshot_at);

CREATE INDEX IF NOT EXISTS idx_triage_reviewed
    ON triage_decisions(reviewed_at);

CREATE INDEX IF NOT EXISTS idx_predictions_run
    ON model_predictions(run_id);
