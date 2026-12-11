//! Durable response turns. Each row stores only that turn's input and output.

use std::fmt::Display;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use rusqlite::{params, Connection, ErrorCode, OptionalExtension};
use serde::Deserialize;
use serde_json::Value;

use crate::api::ApiError;

pub(crate) struct ResponseStore(Mutex<Connection>);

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
        Ok(Self(Mutex::new(connection)))
    }

    pub(crate) fn insert(&self, input: &[Value], response: &Value) -> Result<(), ApiError> {
        let input = serde_json::to_string(input).map_err(storage_error)?;
        let payload = serde_json::to_string(response).map_err(storage_error)?;
        self.connection()?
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
            .connection()?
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
        let connection = self.connection()?;
        let mut query = connection
            .prepare_cached(
                "WITH RECURSIVE history(id, depth) AS (
                     SELECT id, 0 FROM responses WHERE id = ?1
                     UNION ALL
                     SELECT r.previous_response_id, h.depth + 1
                     FROM history h JOIN responses r ON r.id = h.id
                     WHERE r.previous_response_id IS NOT NULL
                 )
                 SELECT r.input_json, r.response_json
                 FROM history h JOIN responses r ON r.id = h.id
                 ORDER BY h.depth DESC",
            )
            .map_err(storage_error)?;
        let mut rows = query.query([id]).map_err(storage_error)?;
        let mut found = false;
        let mut items = Vec::new();
        while let Some(row) = rows.next().map_err(storage_error)? {
            found = true;
            let input: String = row.get(0).map_err(storage_error)?;
            let response: String = row.get(1).map_err(storage_error)?;
            let input: Vec<Value> = serde_json::from_str(&input).map_err(storage_error)?;
            let response: StoredOutput = serde_json::from_str(&response).map_err(storage_error)?;
            items.extend(input);
            items.extend(response.output);
        }
        if !found {
            return Err(missing(id));
        }
        Ok(items)
    }

    fn connection(&self) -> Result<MutexGuard<'_, Connection>, ApiError> {
        self.0.lock().map_err(storage_error)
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
                .connection()
                .unwrap()
                .pragma_update(None, "journal_mode", "DELETE")
                .unwrap();
            store.insert(std::slice::from_ref(&user), &root).unwrap();
        }
        {
            let store = ResponseStore::open(&path).unwrap();
            {
                let connection = store.connection().unwrap();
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
