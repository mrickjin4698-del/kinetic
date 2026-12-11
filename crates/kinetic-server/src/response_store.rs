//! Durable response turns. Each row stores only that turn's input and output.

use std::cmp::Reverse;
use std::fmt::Display;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use rusqlite::{params, Connection, ErrorCode, OpenFlags, OptionalExtension};
use serde::Deserialize;
use serde_json::Value;

use crate::api::ApiError;

pub(crate) struct ResponseStore {
    // Close the reader first so the last writer can checkpoint the WAL.
    reader: Option<Mutex<Connection>>,
    writer: Mutex<Connection>,
}

#[derive(Deserialize)]
struct StoredOutput {
    output: Vec<Value>,
}

impl ResponseStore {
    pub(crate) fn open(path: &Path) -> rusqlite::Result<Self> {
        let connection = Connection::open(path)?;
        connection.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA synchronous = FULL;
             CREATE TABLE IF NOT EXISTS responses (
                 id TEXT PRIMARY KEY NOT NULL,
                 previous_response_id TEXT REFERENCES responses(id),
                 input_json TEXT NOT NULL,
                 response_json TEXT NOT NULL
             );",
        )?;
        // Switching an existing rollback database to WAL requires an
        // exclusive lock. A concurrent connection can defer the switch.
        match connection.pragma_update(None, "journal_mode", "WAL") {
            Ok(()) => {}
            Err(error)
                if matches!(
                    error.sqlite_error_code(),
                    Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
                ) => {}
            Err(error) => return Err(error),
        }
        // A WAL reader can load committed turns while the writer waits for
        // SQLite's write lock or syncs a new response. Private temporary and
        // in-memory stores use their original connection.
        let reader = connection
            .path()
            .filter(|path| !path.is_empty())
            .and_then(|path| {
                let mode: String = connection
                    .pragma_query_value(None, "journal_mode", |row| row.get(0))
                    .ok()?;
                if mode != "wal" {
                    return None;
                }
                let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
                Connection::open_with_flags(path, flags)
                    .ok()
                    .map(Mutex::new)
            });
        Ok(Self {
            reader,
            writer: Mutex::new(connection),
        })
    }

    pub(crate) fn insert(&self, input: &[Value], response: &Value) -> Result<(), ApiError> {
        let input = serde_json::to_string(input).map_err(storage_error)?;
        let payload = serde_json::to_string(response).map_err(storage_error)?;
        self.writer
            .lock()
            .map_err(storage_error)?
            .execute(
                "INSERT INTO responses (id, previous_response_id, input_json, response_json)
                 VALUES (?1, ?2, ?3, ?4)",
                params![
                    response["id"].as_str(),
                    response["previous_response_id"].as_str(),
                    input,
                    payload
                ],
            )
            .map_err(storage_error)?;
        Ok(())
    }

    pub(crate) fn get(&self, id: &str) -> Result<Value, ApiError> {
        let response: String = self
            .reader()?
            .query_row(
                "SELECT response_json FROM responses WHERE id = ?1",
                [id],
                |row| row.get(0),
            )
            .optional()
            .map_err(storage_error)?
            .ok_or_else(|| missing(id))?;
        serde_json::from_str(&response).map_err(storage_error)
    }

    /// Loads the selected branch, from its root through the requested turn.
    pub(crate) fn history(&self, id: &str) -> Result<Vec<Value>, ApiError> {
        let connection = self.reader()?;
        let mut query = connection
            .prepare_cached(
                "WITH RECURSIVE history(turn, parent, depth) AS (
                     SELECT rowid, previous_response_id, 0 FROM responses WHERE id = ?1
                     UNION ALL
                     SELECT r.rowid, r.previous_response_id, h.depth + 1
                     FROM history h JOIN responses r ON r.id = h.parent
                 )
                 SELECT h.depth, r.input_json, r.response_json
                 FROM history h JOIN responses r ON r.rowid = h.turn",
            )
            .map_err(storage_error)?;
        let mut rows = query.query([id]).map_err(storage_error)?;
        let mut turns = Vec::new();
        while let Some(row) = rows.next().map_err(storage_error)? {
            let depth: i64 = row.get(0).map_err(storage_error)?;
            let text = |column: usize| {
                row.get_ref(column)
                    .map_err(storage_error)?
                    .as_str()
                    .map_err(storage_error)
            };
            let mut items: Vec<Value> = serde_json::from_str(text(1)?).map_err(storage_error)?;
            let response: StoredOutput = serde_json::from_str(text(2)?).map_err(storage_error)?;
            items.extend(response.output);
            turns.push((depth, items));
        }
        if turns.is_empty() {
            return Err(missing(id));
        }
        // Sort the decoded turns to avoid SQLite copying full JSON rows into
        // its sorter. Depth zero is the selected leaf.
        turns.sort_unstable_by_key(|(depth, _)| Reverse(*depth));
        Ok(turns.into_iter().flat_map(|(_, items)| items).collect())
    }

    fn reader(&self) -> Result<MutexGuard<'_, Connection>, ApiError> {
        self.reader
            .as_ref()
            .unwrap_or(&self.writer)
            .lock()
            .map_err(storage_error)
    }
}

pub(crate) fn missing(id: &str) -> ApiError {
    ApiError {
        status: 404,
        message: format!("response {id:?} was not found"),
    }
}

fn storage_error(error: impl Display) -> ApiError {
    eprintln!("kinetic: Responses store: {error}");
    ApiError {
        status: 500,
        message: "the Responses store could not complete the operation".into(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use serde_json::json;

    use super::*;

    #[test]
    fn file_store_opens_existing_rows_with_wal_and_full_sync() {
        let path = std::env::temp_dir().join(format!(
            "kinetic-responses-{:016x}.sqlite3",
            crate::server::id_nonce()
        ));
        let root = json!({"id": "root", "output": []});
        let user = json!({"role": "user", "content": "Read the east gauge."});
        {
            let store = ResponseStore::open(&path).unwrap();
            store
                .writer
                .lock()
                .unwrap()
                .pragma_update(None, "journal_mode", "DELETE")
                .unwrap();
            store.insert(std::slice::from_ref(&user), &root).unwrap();
        }
        {
            let store = ResponseStore::open(&path).unwrap();
            {
                let connection = store.writer.lock().unwrap();
                let journal: String = connection
                    .pragma_query_value(None, "journal_mode", |row| row.get(0))
                    .unwrap();
                let synchronous: i64 = connection
                    .pragma_query_value(None, "synchronous", |row| row.get(0))
                    .unwrap();
                assert_eq!(journal, "wal");
                assert_eq!(synchronous, 2);
            }
            assert_eq!(store.get("root").unwrap(), root);
            assert_eq!(store.history("root").unwrap(), [user]);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn wal_reads_committed_history_while_the_writer_has_a_pending_turn() {
        let path = std::env::temp_dir().join(format!(
            "kinetic-responses-{:016x}.sqlite3",
            crate::server::id_nonce()
        ));
        let store = ResponseStore::open(&path).unwrap();
        let user = json!({"role": "user", "content": "Read the east gauge."});
        store
            .insert(
                std::slice::from_ref(&user),
                &json!({"id": "root", "output": []}),
            )
            .unwrap();

        let answer = json!({"role": "assistant", "content": "18"});
        let response = json!({"id": "next", "previous_response_id": "root", "output": [answer]});
        let (history, uncommitted) = std::thread::scope(|scope| {
            let mut writer = store.writer.lock().unwrap();
            let transaction = writer.transaction().unwrap();
            transaction
                .execute(
                    "INSERT INTO responses VALUES ('next', 'root', '[]', ?1)",
                    [response.to_string()],
                )
                .unwrap();

            let (send, receive) = mpsc::channel();
            let store = &store;
            scope.spawn(move || {
                let _ = send.send((store.history("root"), store.get("next")));
            });
            let view = receive.recv_timeout(Duration::from_secs(2));
            transaction.commit().unwrap();
            drop(writer);
            view
        })
        .expect("read while the writer transaction is open");
        assert_eq!(history.unwrap(), [user.clone()]);
        assert_eq!(uncommitted.unwrap_err().status, 404);
        assert_eq!(store.get("next").unwrap(), response);
        assert_eq!(store.history("next").unwrap(), [user, answer]);
        drop(store);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn stored_history_follows_the_selected_branch() {
        let store = ResponseStore::open(Path::new(":memory:")).unwrap();
        let user = json!({"role": "user", "content": "Check both gauges."});
        let call = json!({"type": "function_call", "call_id": "call_1", "name": "read", "arguments": "{}"});
        let root = json!({
            "id": "root", "previous_response_id": null, "output": [call],
            "instructions": "Only for this turn."
        });
        store.insert(std::slice::from_ref(&user), &root).unwrap();
        assert_eq!(store.get("root").unwrap(), root);

        for (id, reading) in [("low", "18"), ("high", "34")] {
            let result =
                json!({"type": "function_call_output", "call_id": "call_1", "output": reading});
            let answer = json!({"role": "assistant", "content": reading});
            store
                .insert(
                    std::slice::from_ref(&result),
                    &json!({"id": id, "previous_response_id": "root", "output": [answer]}),
                )
                .unwrap();
            assert_eq!(
                store.history(id).unwrap(),
                [user.clone(), call.clone(), result, answer]
            );
        }
        assert_eq!(store.history("missing").unwrap_err().status, 404);
    }
}
