use std::{env, io::Cursor, time::Duration};
use bytes::Bytes;
use discord::{model::ChannelId, Discord};
use lisudoku_ocr::{LoadImageError, ParseImageOutput};
use roux::inbox::InboxData;
use crate::LISUDOKU_BASE_URL;

// const DISCORD_SERVER_ID: ServerId = ServerId(1054785451371806871);
const DISCORD_REDDIT_BOT_CHANNEL_ID: ChannelId = ChannelId(1082919024884723843); // #reddit-bot
const DISCORD_VISION_CHANNEL_ID: ChannelId = ChannelId(1291916832197840987); // #sudoku-vision
const DISCORD_NOTIFY_TIMEOUT: Duration = Duration::from_secs(10);

pub fn notify_about_mention(mention: &InboxData) -> Result<(), Box<dyn std::error::Error>> {
  println!("Sending message to discord");

  let post_url = format!("https://www.reddit.com{}", mention.context);
  let message = format!("I was mentioned in this comment {}", post_url);

  // Notifications are best-effort; skip if the bot isn't configured.
  let Ok(discord_token) = env::var("DISCORD_TOKEN") else {
    eprintln!("Expected discord token. Will not post to discord.");
    return Ok(())
  };

  let discord = Discord::from_bot_token(&discord_token)?;
  discord.send_message(DISCORD_REDDIT_BOT_CHANNEL_ID, &message, "", false)?;

  println!("Sent message to discord");

  Ok(())
}

pub fn notify_about_vision_request(parse_image_result: &Result<ParseImageOutput, LoadImageError>) {
  // Notifications are best-effort; skip if the bot isn't configured.
  let Ok(discord_token) = env::var("DISCORD_TOKEN") else {
    eprintln!("Expected discord token. Will not post to discord.");
    return
  };

  let message = match parse_image_result {
    Ok(parse_image_output) => {
      match &parse_image_output.result {
        Ok(ocr_result) => {
          let grid_string = ocr_result.constraints.to_import_string();
          let constraints_json = serde_json::to_string(&ocr_result.constraints).unwrap();
          let lz_string = lz_str::compress_to_base64(&constraints_json);
          let solver_link = format!("{}/solver?import={}", LISUDOKU_BASE_URL, lz_string);
          format!("Found grid `{}` ([link]({}))", grid_string, solver_link)
        },
        Err(e) => e.to_string(),
      }
    },
    Err(e) => e.to_string(),
  };

  let image_bytes = parse_image_result.as_ref().ok().map(|output| output.bytes.clone());

  // discord-rs is blocking, so send off the async runtime and don't hold up the response.
  tokio::spawn(async move {
    let send_task = tokio::task::spawn_blocking(move || {
      send_vision_message(&discord_token, &message, image_bytes)
    });

    match tokio::time::timeout(DISCORD_NOTIFY_TIMEOUT, send_task).await {
      Ok(Ok(Ok(()))) => println!("Successfully sent discord notification"),
      Ok(Ok(Err(e))) => eprintln!("Error in discord notification: {}", e),
      Ok(Err(e)) => eprintln!("Discord notification task failed: {}", e),
      Err(_) => eprintln!("Discord notification timed out"),
    }
  });
}

fn send_vision_message(discord_token: &str, message: &str, image_bytes: Option<Bytes>) -> Result<(), discord::Error> {
  let discord = Discord::from_bot_token(discord_token)?;

  if let Some(image_bytes) = image_bytes {
    let image_data_buffer = Cursor::new(image_bytes);
    discord.send_file(DISCORD_VISION_CHANNEL_ID, message, image_data_buffer, "image.png")?;
  } else {
    discord.send_message(DISCORD_VISION_CHANNEL_ID, message, "", false)?;
  }

  Ok(())
}
