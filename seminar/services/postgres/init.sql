\set ON_ERROR_STOP on
BEGIN;
CREATE TABLE news (
    id text PRIMARY KEY,
    title text NOT NULL,
    url text NOT NULL UNIQUE,
    summary text NOT NULL
);
\copy news(id,title,url,summary) FROM '/seed/news.csv' WITH (FORMAT csv, HEADER true)
CREATE INDEX news_search ON news USING gin (
    to_tsvector('simple', title || ' ' || summary)
);
CREATE ROLE archive_reader LOGIN PASSWORD 'local-reader';
GRANT CONNECT ON DATABASE seminar TO archive_reader;
GRANT USAGE ON SCHEMA public TO archive_reader;
GRANT SELECT ON news TO archive_reader;
COMMIT;
