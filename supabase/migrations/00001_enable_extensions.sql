-- Enable required PostgreSQL extensions

-- pgvector for embedding similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- UUID generation
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Crypto functions (for content hashing)
CREATE EXTENSION IF NOT EXISTS pgcrypto;
