ALTER TABLE activity ADD COLUMN session_id TEXT REFERENCES activity(id);
CREATE TRIGGER session_owner BEFORE INSERT ON activity WHEN NEW.session_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM activity a WHERE a.id=NEW.session_id AND a.kind='session' AND a.topic=NEW.topic) BEGIN SELECT RAISE(ABORT,'Session belongs to a different topic or is missing'); END;
