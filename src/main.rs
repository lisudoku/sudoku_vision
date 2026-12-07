use std::env;
use std::net::{IpAddr, SocketAddr};
use std::time::Duration;
use discord::notify_about_vision_request;
use lisudoku_ocr::{LoadImageError, ParseImageConfig, ParseImageError, ParseImageOutput, parse_image_from_bytes};
use reqwest::Url;
use warp::Filter;
use bytes::Bytes;
use warp::http::StatusCode;
use futures::StreamExt;
use warp::Buf;

mod steps;
mod reddit;
mod discord;
mod job;

const SERVER_PORT: u16 = 8080;

const LISUDOKU_BASE_URL: &str = "https://lisudoku.xyz";

const IMAGE_FETCH_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;

#[tokio::main]
async fn main() {
  if env::var("RUN_JOB").is_ok() {
    job::run_job().await.unwrap();
    return
  }

  println!("Starting app in server mode");

  // Reddit bot feature job
  // let job_interval_str = env::var("JOB_INTERVAL").unwrap_or(String::from("60"));
  // let job_interval = job_interval_str.parse::<u64>().unwrap();
  // println!("JOB_INTERVAL = {}", job_interval);
  // tokio::spawn({
  //   async move {
  //     run_scheduler(job_interval).await
  //   }
  // });

  let server_port = env::var("PORT").ok().and_then(|port| port.parse::<u16>().ok()).unwrap_or(SERVER_PORT);
  println!("Starting server on port {server_port}");

  lisudoku_ocr::init_logging();

  let health_route = warp::path("up")
    .and(warp::path::end())
    .and(warp::get())
    .map(|| warp::reply::with_status("ok", StatusCode::OK));

  let root_route = warp::path::end()
    .and(warp::get())
    .map(|| {
      warp::reply::json(&"Lisudoku vision is online")
    });

  let ocr_route = warp::path("parse_sudoku_image")
    .and(warp::path::end())
    .and(warp::post())
    .and(warp::multipart::form())
    .and_then(ocr_route_handler);

  let cors = warp::cors()
    .allow_origin("http://localhost:5173")
    .allow_origin(LISUDOKU_BASE_URL)
    .allow_methods(vec!["GET", "POST"])
    .allow_headers(vec!["content-type"]);

  let routes = ocr_route.or(health_route).or(root_route).with(cors);

  warp::serve(routes)
    .run(([0, 0, 0, 0, 0, 0, 0, 0], server_port))
    .await;
}

#[derive(Clone)]
struct ParsedParams {
  file_content: Option<Bytes>,
  file_url: Option<String>,
  check_candidates: bool,
  check_kropki: bool,
}

fn handle_error(message: &str, status: StatusCode) -> Box<dyn warp::Reply> {
  let error_response = serde_json::json!({
    "error": message,
  });
  Box::new(warp::reply::with_status(
    warp::reply::json(&error_response),
    status,
  ))
}

fn load_image_error_status(error: &LoadImageError) -> StatusCode {
  match error {
    LoadImageError::Status(_) => StatusCode::BAD_GATEWAY,
    LoadImageError::Request(_) | LoadImageError::FileRead(_) => StatusCode::BAD_REQUEST,
  }
}

fn parse_image_error_status(error: &ParseImageError) -> StatusCode {
  match error {
    ParseImageError::Decode(_) | ParseImageError::NoGrid => StatusCode::BAD_REQUEST,
    ParseImageError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
  }
}

async fn ocr_route_handler(form: warp::multipart::FormData) -> Result<Box<dyn warp::Reply>, warp::Rejection> {
  let params = match parse_params(form).await {
    Ok(p) => p,
    Err(message) => {
      return Ok(handle_error(&message, StatusCode::BAD_REQUEST))
    },
  };

  let parse_image_result = parse_image(params).await;

  notify_about_vision_request(&parse_image_result);

  let ocr_result = match parse_image_result {
    Ok(parse_image_output) => {
      match parse_image_output.result {
        Ok(ocr_result) => ocr_result,
        Err(e) => {
          return Ok(handle_error(&e.to_string(), parse_image_error_status(&e)))
        },
      }
    },
    Err(e) => {
      return Ok(handle_error(&e.to_string(), load_image_error_status(&e)))
    },
  };

  let ocr_result_json = serde_json::json!(&ocr_result);

  Ok(Box::new(warp::reply::json(&ocr_result_json)))
}

async fn read_part_bytes(mut part: warp::multipart::Part) -> Result<Vec<u8>, String> {
  let mut bytes = Vec::new();
  while let Some(chunk) = part.data().await {
    let chunk = chunk.map_err(|e| format!("Failed to read multipart field: {}", e))?;
    bytes.extend_from_slice(chunk.chunk());
  }
  Ok(bytes)
}

async fn read_part_text(part: warp::multipart::Part) -> Result<String, String> {
  let bytes = read_part_bytes(part).await?;
  Ok(String::from_utf8_lossy(&bytes).to_string())
}

async fn parse_params(form: warp::multipart::FormData) -> Result<ParsedParams, String> {
  let mut file_content: Option<Bytes> = None;
  let mut file_url: Option<String> = None;
  let mut check_candidates = false;
  let mut check_kropki = false;

  let mut parts = form;
  while let Some(part) = parts.next().await {
    let part = part.map_err(|e| format!("Failed to read multipart field: {}", e))?;
    let name = part.name().to_string();
    match name.as_str() {
      "file_url" => {
        let str = read_part_text(part).await?;
        if !str.is_empty() {
          if Url::parse(&str).is_err() {
            return Err("file_url is not a URL".to_string())
          }
          file_url = Some(str);
        }
      },
      "file_content" => {
        let file_contents = read_part_bytes(part).await?;
        if !file_contents.is_empty() {
          file_content = Some(Bytes::from(file_contents));
        }
      },
      "check_candidates" => {
        check_candidates = read_part_text(part).await? == "true";
      },
      "check_kropki" => {
        check_kropki = read_part_text(part).await? == "true";
      },
      _ => {},
    }
  }

  if file_content.is_none() && file_url.is_none() {
    return Err("Provide file_content or file_url".to_string())
  }

  Ok(ParsedParams{
    file_content,
    file_url,
    check_candidates,
    check_kropki,
  })
}

async fn parse_image(params: ParsedParams) -> Result<ParseImageOutput, LoadImageError> {
  let config = ParseImageConfig{ check_candidates: params.check_candidates, check_kropki: params.check_kropki };
  if let Some(file_url) = params.file_url {
    let image_bytes = fetch_image_bytes(&file_url).await?;
    return Ok(parse_image_from_bytes(image_bytes, config))
  }
  if let Some(file_content) = params.file_content {
    return Ok(parse_image_from_bytes(file_content, config))
  }
  panic!("No params available");
}

async fn fetch_image_bytes(file_url: &str) -> Result<Bytes, LoadImageError> {
  let url = Url::parse(file_url)
    .map_err(|_| LoadImageError::Request("file_url is not a URL".to_string()))?;
  let addrs = resolve_public_addrs(&url).await.map_err(LoadImageError::Request)?;
  let host = url.host_str().ok_or_else(|| LoadImageError::Request("URL is missing a host".to_string()))?;

  let client = reqwest::Client::builder()
    .timeout(IMAGE_FETCH_TIMEOUT)
    .redirect(reqwest::redirect::Policy::none())
    // Pin the validated addresses so DNS can't be rebound to an internal IP.
    .resolve_to_addrs(host, &addrs)
    .build()
    .map_err(|e| LoadImageError::Request(e.to_string()))?;

  let mut response = client
    .get(url)
    .send()
    .await
    .map_err(|e| LoadImageError::Request(e.to_string()))?;

  if !response.status().is_success() {
    return Err(LoadImageError::Status(response.status().as_u16()))
  }

  if response.content_length().is_some_and(|length| length > MAX_IMAGE_BYTES as u64) {
    return Err(image_too_large_error())
  }

  let mut image_bytes = Vec::new();
  while let Some(chunk) = response.chunk().await.map_err(|e| LoadImageError::Request(e.to_string()))? {
    if image_bytes.len() + chunk.len() > MAX_IMAGE_BYTES {
      return Err(image_too_large_error())
    }
    image_bytes.extend_from_slice(&chunk);
  }

  Ok(Bytes::from(image_bytes))
}

async fn resolve_public_addrs(url: &Url) -> Result<Vec<SocketAddr>, String> {
  if url.scheme() != "http" && url.scheme() != "https" {
    return Err(format!("Unsupported URL scheme '{}'", url.scheme()))
  }

  let host = url.host_str().ok_or_else(|| "URL is missing a host".to_string())?;
  // Url keeps IPv6 literals wrapped in brackets, which lookup_host doesn't accept.
  let lookup_host = host.trim_start_matches('[').trim_end_matches(']');
  let port = url.port_or_known_default().ok_or_else(|| "URL is missing a port".to_string())?;

  let addrs: Vec<SocketAddr> = tokio::net::lookup_host((lookup_host, port))
    .await
    .map_err(|e| format!("Could not resolve host '{}': {}", host, e))?
    .collect();

  if addrs.is_empty() {
    return Err(format!("Could not resolve host '{}'", host))
  }
  if addrs.iter().any(|addr| is_private_ip(addr.ip())) {
    return Err("file_url points to a private address".to_string())
  }

  Ok(addrs)
}

fn is_private_ip(ip: IpAddr) -> bool {
  match ip {
    IpAddr::V4(ip) => ip.is_private() || ip.is_loopback() || ip.is_link_local() || ip.is_unspecified(),
    IpAddr::V6(ip) => {
      ip.is_loopback() || ip.is_unique_local() || ip.is_unicast_link_local() || ip.is_unspecified() ||
        ip.to_ipv4_mapped().is_some_and(|ipv4| is_private_ip(IpAddr::V4(ipv4)))
    },
  }
}

fn image_too_large_error() -> LoadImageError {
  LoadImageError::Request(format!("Image exceeds the maximum size of {} bytes", MAX_IMAGE_BYTES))
}
