use anyhow::Result;
use fitparser::profile::MesgNum;
use opencv::prelude::*;
use opencv::{
  core::{Scalar, Size},
  imgproc,
  videoio::{VideoWriter, VideoWriterTrait},
};
use std::fs::File;

const OUTPUT_FILE: &str = "outputs/pace.mp4";

fn speed_to_pace(speed: f32) -> String {
  if speed <= 0.0 {
    return String::from("0:00");
  }

  // speed is in m/s, pace = time per km
  let pace_seconds = 1000.0 / speed; // seconds per km
  let minutes = (pace_seconds / 60.0).floor() as u32;
  let seconds = (pace_seconds % 60.0).round() as u32;

  format!("{}:{:02}", minutes, seconds)
}

pub fn read_fit_file() -> Result<Vec<String>, Box<dyn std::error::Error>> {
  println!(
    "Parsing FIT files using Profile version: {:?}",
    fitparser::profile::VERSION
  );

  let mut paces: Vec<String> = Vec::new();
  let mut fp = File::open("source/run.fit")?;

  for data in fitparser::from_reader(&mut fp)? {
    if data.kind() == MesgNum::Record {
      for field in data.fields() {
        match field.name() {
          "enhanced_speed" => match field.value() {
            fitparser::Value::Float32(v) => {
              paces.push(speed_to_pace(*v));
            }
            fitparser::Value::Float64(v) => {
              paces.push(speed_to_pace(*v as f32));
            }
            _ => {}
          },
          _ => {}
        }
      }
    }
  }

  Ok(paces)
}

pub fn pace_video() -> Result<()> {
  let paces = read_fit_file().unwrap();
  // Video properties
  let width = 640;
  let height = 480;
  let fps = 30.0; // frames per second, 1 number per second
  let fourcc = VideoWriter::fourcc('M', 'P', '4', 'V')?;

  // Create VideoWriter
  let mut writer = VideoWriter::new(OUTPUT_FILE, fourcc, fps, Size::new(width, height), true)?;

  // Loop through numbers
  for num in &paces {
    // Create black frame
    let mut frame = Mat::zeros(height, width, opencv::core::CV_8UC3)?.to_mat()?;

    // Text settings
    let text = format!("{}", num);
    let font = imgproc::FONT_ITALIC;
    let scale = 3.0;
    let thickness = 3;

    // Get text size
    let text_size = imgproc::get_text_size(&text, font, scale, thickness, &mut 0)?;
    let x = (width - text_size.width) / 2;
    let y = (height + text_size.height) / 2;

    // Put white text in the center
    imgproc::put_text(
      &mut frame,
      &text,
      opencv::core::Point::new(x, y),
      font,
      scale,
      Scalar::new(255.0, 255.0, 255.0, 0.0),
      thickness,
      imgproc::LINE_AA,
      false,
    )?;

    // Write frame to video
    writer.write(&frame)?;
  }

  println!("Video created: {}", OUTPUT_FILE);
  Ok(())
}
