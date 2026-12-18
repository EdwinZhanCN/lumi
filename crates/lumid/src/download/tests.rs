use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    sync::{Arc, Mutex},
};

use lumi_config::Backend;

use super::*;

/// How the test server answers the next request for a path.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    /// Send the headers for the whole body, then only this many bytes.
    CutAfter(usize),
    /// Answer a range request with the whole file.
    IgnoreRange,
}

#[derive(Default)]
struct Server {
    files: HashMap<String, Vec<u8>>,
    faults: Mutex<HashMap<String, Vec<Fault>>>,
    /// Each request as its path and its range header.
    requests: Mutex<Vec<(String, Option<String>)>>,
}

impl Server {
    fn start(self) -> (Arc<Self>, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = Arc::new(self);
        let shared = Arc::clone(&server);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { break };
                let server = Arc::clone(&shared);
                std::thread::spawn(move || server.answer(stream));
            }
        });
        (server, url)
    }

    fn answer(&self, mut stream: std::net::TcpStream) {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let path = line.split(' ').nth(1).unwrap_or_default().to_owned();
        let mut range = None;
        loop {
            let mut header = String::new();
            reader.read_line(&mut header).unwrap();
            if header.trim().is_empty() {
                break;
            }
            if let Some((name, value)) = header.split_once(':')
                && name.eq_ignore_ascii_case("range")
            {
                range = Some(value.trim().to_owned());
            }
        }
        self.requests
            .lock()
            .unwrap()
            .push((path.clone(), range.clone()));
        let fault = self
            .faults
            .lock()
            .unwrap()
            .get_mut(&path)
            .and_then(|faults| (!faults.is_empty()).then(|| faults.remove(0)));
        let Some(body) = self.files.get(&path) else {
            let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n");
            return;
        };
        let start = range
            .filter(|_| fault != Some(Fault::IgnoreRange))
            .and_then(|range| {
                range
                    .strip_prefix("bytes=")?
                    .strip_suffix('-')?
                    .parse()
                    .ok()
            });
        let head = match start {
            Some(start) if start >= body.len() => {
                let _ = stream
                    .write_all(b"HTTP/1.1 416 Range Not Satisfiable\r\ncontent-length: 0\r\n\r\n");
                return;
            }
            Some(start) => format!(
                "HTTP/1.1 206 Partial Content\r\ncontent-length: {}\r\ncontent-range: bytes {start}-{}/{}\r\n\r\n",
                body.len() - start,
                body.len() - 1,
                body.len()
            ),
            None => format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n", body.len()),
        };
        let mut payload = &body[start.unwrap_or(0)..];
        if let Some(Fault::CutAfter(bytes)) = fault {
            payload = &payload[..bytes.min(payload.len())];
        }
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(payload);
    }

    fn fail_next(&self, path: &str, faults: &[Fault]) {
        self.faults
            .lock()
            .unwrap()
            .insert(path.to_owned(), faults.to_vec());
    }

    fn requests(&self) -> Vec<(String, Option<String>)> {
        self.requests.lock().unwrap().clone()
    }
}

#[derive(Default)]
struct Recorder {
    progress: Mutex<Vec<(u64, Option<u64>)>>,
    warnings: Mutex<Vec<String>>,
}

impl Observer for Recorder {
    fn progress(&self, done: u64, total: Option<u64>) {
        self.progress.lock().unwrap().push((done, total));
    }

    fn warn(&self, message: String) {
        self.warnings.lock().unwrap().push(message);
    }

    fn stopping(&self) -> bool {
        false
    }
}

struct Bundle {
    dir: PathBuf,
    model: ConfiguredModel,
    tokenizer: Vec<u8>,
    encoder: Vec<u8>,
}

impl Drop for Bundle {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

const TOKENIZER: &str = "/edvv1n/siglip2-base-patch16-224/resolve/v1/v1/tokenizer.json";
const ENCODER: &str = "/edvv1n/siglip2-base-patch16-224/resolve/v1/v1/encoder/cpu.vmfb";

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// A two-file bundle with an installed manifest, and a server for it.
fn bundle(name: &str) -> (Bundle, Arc<Server>, Downloader) {
    let dir = std::env::temp_dir().join(format!("lumid-download-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let root = dir.join("siglip2-base-patch16-224/v1");
    std::fs::create_dir_all(&root).unwrap();
    let tokenizer = b"{\"tokens\": []}".to_vec();
    let encoder: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    std::fs::write(
        root.join("manifest.toml"),
        format!(
            r#"schema_version = 1
model_id = "siglip2-base-patch16-224"
tokenizer = {{ path = "tokenizer.json", sha256 = "{}", size = {} }}

[[encoder]]
backend = "cpu"
os = ["macos", "linux", "windows"]
arch = ["aarch64", "x86_64"]
max_batch = 8
vmfb = {{ path = "encoder/cpu.vmfb", sha256 = "{}", size = {} }}
"#,
            sha(&tokenizer),
            tokenizer.len(),
            sha(&encoder),
            encoder.len()
        ),
    )
    .unwrap();
    let server = Server {
        files: HashMap::from([
            (TOKENIZER.to_owned(), tokenizer.clone()),
            (ENCODER.to_owned(), encoder.clone()),
        ]),
        ..Default::default()
    };
    let (server, url) = server.start();
    let mut downloader = Downloader::new(&Download { endpoint: url }).unwrap();
    downloader.retry_delay = Duration::ZERO;
    let model = ConfiguredModel {
        id: catalog::SIGLIP2_BASE.into(),
        revision: "v1".into(),
        space_id: Some("siglip2-base-patch16-224/v1".into()),
        dataset: None,
        manifest: root.join("manifest.toml"),
        backend: Backend::Cpu,
    };
    let bundle = Bundle {
        dir,
        model,
        tokenizer,
        encoder,
    };
    (bundle, server, downloader)
}

impl Bundle {
    fn root(&self) -> &Path {
        self.model.manifest.parent().unwrap()
    }

    fn assert_installed(&self) {
        let root = self.root();
        assert_eq!(
            std::fs::read(root.join("tokenizer.json")).unwrap(),
            self.tokenizer
        );
        assert_eq!(
            std::fs::read(root.join("encoder/cpu.vmfb")).unwrap(),
            self.encoder
        );
        assert!(!root.join("encoder/cpu.vmfb.part").exists());
    }

    fn total(&self) -> u64 {
        (self.tokenizer.len() + self.encoder.len()) as u64
    }
}

fn install() -> tokio::runtime::Runtime {
    let _ = rustls::crypto::ring::default_provider().install_default();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

#[test]
fn installs_missing_files_and_reports_progress() {
    let runtime = install();
    let (bundle, server, downloader) = bundle("fresh");
    let recorder = Recorder::default();
    runtime
        .block_on(ensure(&bundle.model, Some(&downloader), &recorder))
        .unwrap();
    bundle.assert_installed();
    let progress = recorder.progress.lock().unwrap().clone();
    assert_eq!(progress.first(), Some(&(0, Some(bundle.total()))));
    assert_eq!(
        progress.last(),
        Some(&(bundle.total(), Some(bundle.total())))
    );
    assert!(progress.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    assert_eq!(server.requests().len(), 2);

    // An installed bundle needs no requests.
    runtime
        .block_on(ensure(&bundle.model, Some(&downloader), &recorder))
        .unwrap();
    assert_eq!(server.requests().len(), 2);
}

#[test]
fn resumes_a_partial_download() {
    let runtime = install();
    let (bundle, server, downloader) = bundle("resume");
    std::fs::write(bundle.root().join("tokenizer.json"), &bundle.tokenizer).unwrap();
    std::fs::create_dir_all(bundle.root().join("encoder")).unwrap();
    std::fs::write(
        bundle.root().join("encoder/cpu.vmfb.part"),
        &bundle.encoder[..100_000],
    )
    .unwrap();
    let recorder = Recorder::default();
    runtime
        .block_on(ensure(&bundle.model, Some(&downloader), &recorder))
        .unwrap();
    bundle.assert_installed();
    assert_eq!(
        server.requests(),
        [(ENCODER.to_owned(), Some("bytes=100000-".to_owned()))]
    );
    let first = recorder.progress.lock().unwrap()[0];
    assert_eq!(first.0, bundle.tokenizer.len() as u64);
}

#[test]
fn retries_an_interrupted_response_from_where_it_stopped() {
    let runtime = install();
    let (bundle, server, downloader) = bundle("interrupted");
    server.fail_next(ENCODER, &[Fault::CutAfter(120_000)]);
    let recorder = Recorder::default();
    runtime
        .block_on(ensure(&bundle.model, Some(&downloader), &recorder))
        .unwrap();
    bundle.assert_installed();
    let ranges: Vec<_> = server
        .requests()
        .into_iter()
        .filter(|(path, _)| path == ENCODER)
        .map(|(_, range)| range)
        .collect();
    assert_eq!(ranges, [None, Some("bytes=120000-".to_owned())]);
    assert_eq!(recorder.warnings.lock().unwrap().len(), 1);
}

#[test]
fn restarts_when_the_server_ignores_the_range() {
    let runtime = install();
    let (bundle, server, downloader) = bundle("ignored-range");
    std::fs::create_dir_all(bundle.root().join("encoder")).unwrap();
    std::fs::write(
        bundle.root().join("encoder/cpu.vmfb.part"),
        &bundle.encoder[..5_000],
    )
    .unwrap();
    server.fail_next(ENCODER, &[Fault::IgnoreRange]);
    runtime
        .block_on(ensure(
            &bundle.model,
            Some(&downloader),
            &Recorder::default(),
        ))
        .unwrap();
    bundle.assert_installed();
}

#[test]
fn replaces_a_file_of_the_wrong_size() {
    let runtime = install();
    let (bundle, _server, downloader) = bundle("wrong-size");
    std::fs::write(bundle.root().join("tokenizer.json"), b"stale").unwrap();
    runtime
        .block_on(ensure(
            &bundle.model,
            Some(&downloader),
            &Recorder::default(),
        ))
        .unwrap();
    bundle.assert_installed();
}

#[test]
fn rejects_content_that_fails_the_checksum() {
    let runtime = install();
    let (bundle, _server, downloader) = bundle("checksum");
    // The manifest's hash no longer describes what the server sends.
    let manifest = std::fs::read_to_string(&bundle.model.manifest)
        .unwrap()
        .replace(&sha(&bundle.tokenizer), &sha(b"other"));
    std::fs::write(&bundle.model.manifest, manifest).unwrap();
    let recorder = Recorder::default();
    let err = runtime
        .block_on(ensure(&bundle.model, Some(&downloader), &recorder))
        .unwrap_err();
    assert!(matches!(err, Error::Checksum(_)), "{err}");
    assert_eq!(
        recorder.warnings.lock().unwrap().len(),
        ATTEMPTS as usize - 1
    );
    assert!(!bundle.root().join("tokenizer.json").exists());
    assert!(!bundle.root().join("tokenizer.json.part").exists());
}

#[test]
fn reports_missing_files_without_a_download_source() {
    let runtime = install();
    let (bundle, server, _downloader) = bundle("offline");
    let err = runtime
        .block_on(ensure(&bundle.model, None, &Recorder::default()))
        .unwrap_err()
        .to_string();
    assert!(err.contains("2 of the bundle files"), "{err}");
    assert!(err.contains("[download]"), "{err}");
    assert!(server.requests().is_empty());
}

#[test]
fn writes_the_built_in_manifest_of_a_known_bundle() {
    let runtime = install();
    let (mut bundle, server, downloader) = bundle("built-in");
    std::fs::remove_file(&bundle.model.manifest).unwrap();
    bundle.model.id = catalog::YUNET_SFACE.into();
    bundle.model.manifest = bundle.dir.join("yunet-sface/v1/manifest.toml");

    let offline = runtime
        .block_on(ensure(&bundle.model, None, &Recorder::default()))
        .unwrap_err()
        .to_string();
    assert!(offline.contains("manifest.toml is missing"), "{offline}");
    assert!(!bundle.model.manifest.exists());

    // The test server has none of the YuNet files.
    let err = runtime
        .block_on(ensure(
            &bundle.model,
            Some(&downloader),
            &Recorder::default(),
        ))
        .unwrap_err();
    assert!(matches!(err, Error::Http { retry: false, .. }), "{err}");
    assert_eq!(
        std::fs::read_to_string(&bundle.model.manifest).unwrap(),
        catalog::bundle(catalog::YUNET_SFACE, "v1")
            .unwrap()
            .manifest
    );
    let (path, _) = &server.requests()[0];
    assert!(
        path.starts_with("/edvv1n/yunet-sface/resolve/v1/v1/encoder/"),
        "{path}"
    );

    bundle.model.revision = "v9".into();
    std::fs::remove_file(&bundle.model.manifest).unwrap();
    let unknown = runtime
        .block_on(ensure(
            &bundle.model,
            Some(&downloader),
            &Recorder::default(),
        ))
        .unwrap_err()
        .to_string();
    assert!(
        unknown.contains("not a bundle that lumid can install"),
        "{unknown}"
    );
}

#[test]
fn one_process_installs_a_bundle_at_a_time() {
    let runtime = install();
    let (bundle, server, downloader) = bundle("busy");
    let _held = lock(bundle.root()).unwrap();
    let err = runtime
        .block_on(ensure(
            &bundle.model,
            Some(&downloader),
            &Recorder::default(),
        ))
        .unwrap_err();
    assert!(matches!(err, Error::Busy(_)), "{err}");
    assert!(server.requests().is_empty());
}

#[test]
fn encodes_url_paths() {
    assert_eq!(
        encode("datasets/Tree Of+Life.npy"),
        "datasets/Tree%20Of%2BLife.npy"
    );
    assert_eq!(
        encode("encoder/det-800x608-cpu.vmfb"),
        "encoder/det-800x608-cpu.vmfb"
    );
}

#[test]
fn upgrade_reuses_verified_files_and_fetches_same_size_corruption() {
    let runtime = install();
    let (mut bundle, _, _) = bundle("upgrade");
    let manifest = std::fs::read_to_string(&bundle.model.manifest)
        .unwrap()
        .replace(catalog::SIGLIP2_BASE, catalog::PP_OCRV6_TINY);
    let parent = bundle.dir.join(catalog::PP_OCRV6_TINY);
    let old = parent.join("v1");
    let new = parent.join("v2");
    std::fs::create_dir_all(old.join("encoder")).unwrap();
    std::fs::create_dir_all(&new).unwrap();
    std::fs::write(old.join("tokenizer.json"), &bundle.tokenizer).unwrap();
    let corrupt = vec![0u8; bundle.encoder.len()];
    std::fs::write(old.join("encoder/cpu.vmfb"), &corrupt).unwrap();
    bundle.model.id = catalog::PP_OCRV6_TINY.into();
    bundle.model.revision = "v2".into();
    bundle.model.manifest = new.join("manifest.toml");
    std::fs::write(&bundle.model.manifest, manifest).unwrap();
    let path = "/edvv1n/pp-ocrv6-tiny/resolve/v2/v2/encoder/cpu.vmfb";
    let (server, endpoint) = Server {
        files: HashMap::from([(path.to_owned(), bundle.encoder.clone())]),
        ..Default::default()
    }
    .start();
    let downloader = Downloader::new(&Download { endpoint }).unwrap();
    runtime
        .block_on(ensure(
            &bundle.model,
            Some(&downloader),
            &Recorder::default(),
        ))
        .unwrap();
    assert_eq!(server.requests(), vec![(path.to_owned(), None)]);
    assert_eq!(
        std::fs::read(new.join("tokenizer.json")).unwrap(),
        bundle.tokenizer
    );
    assert_eq!(
        std::fs::read(new.join("encoder/cpu.vmfb")).unwrap(),
        bundle.encoder
    );
    assert_eq!(
        std::fs::read(old.join("encoder/cpu.vmfb")).unwrap(),
        corrupt
    );
}
