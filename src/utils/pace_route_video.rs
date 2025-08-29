use anyhow::{Context, Result};
use fitparser::{Value, profile::MesgNum};
use image::{Rgba, RgbaImage};
use imageproc::drawing::{draw_filled_circle_mut, draw_line_segment_mut};
use opencv::core::Size;
use opencv::{core, imgproc, prelude::*, videoio};
use std::fs::File;

// ---------- CONFIG ----------
const FIT_FILE: &str = "source/run.fit";
const MAP_FILE: &str = "bg.jpg";
const OUTPUT_VIDEO: &str = "outputs/pace_route.mp4";

const TARGET_FRAMES: usize = 25000;
const FPS: f64 = 100.0;
const PADDING_FRAC: f64 = 0.05;
// ----------------------------

// pace conversion
fn speed_to_pace(speed: f32) -> String {
  if speed <= 0.0 {
    return String::from("0:00");
  }
  let pace_seconds = 1000.0 / speed;
  let minutes = (pace_seconds / 60.0).floor() as u32;
  let seconds = (pace_seconds % 60.0).round() as u32;
  format!("{}:{:02}", minutes, seconds)
}

// semicircle -> degrees
fn semicircles_to_degrees(semicircles: i32) -> f64 {
  (semicircles as f64) * (180.0 / (i32::MAX as f64 + 1.0))
}

// parse FIT -> (paces, gps points)
fn read_fit_file() -> Result<(Vec<String>, Vec<(f64, f64)>, Vec<f64>)> {
  let mut paces = Vec::new();
  let mut gps_points = Vec::new();
  let mut distances = Vec::new();
  let mut fp = File::open(FIT_FILE)?;
  for data in fitparser::from_reader(&mut fp)? {
    if data.kind() == MesgNum::Record {
      let mut lat: Option<f64> = None;
      let mut lon: Option<f64> = None;
      let mut pace: Option<String> = None;

      for field in data.fields() {
        match field.name() {
          "enhanced_speed" => match field.value() {
            Value::Float32(v) => pace = Some(speed_to_pace(*v)),
            Value::Float64(v) => pace = Some(speed_to_pace(*v as f32)),
            _ => {}
          },
          "position_lat" => {
            if let Value::SInt32(v) = field.value() {
              lat = Some(semicircles_to_degrees(*v));
            }
          }
          "position_long" => {
            if let Value::SInt32(v) = field.value() {
              lon = Some(semicircles_to_degrees(*v));
            }
          }
          "distance" => {
            if let Value::Float64(v) = field.value() {
              distances.push(*v);
            }
          }
          _ => {}
        }
      }

      if let (Some(lat), Some(lon), Some(pace)) = (lat, lon, pace) {
        gps_points.push((lat, lon));
        paces.push(pace);
      }
    }
  }
  Ok((paces, gps_points, distances))
}

// projection helper
fn lat_to_mercator(lat_deg: f64) -> f64 {
  let lat_rad = lat_deg.to_radians();
  ((std::f64::consts::PI / 4.0) + (lat_rad / 2.0)).tan().ln()
}

pub fn pace_route_video() -> Result<()> {
  let (paces, gps_points, distances) = read_fit_file()?;
  if gps_points.is_empty() {
    anyhow::bail!("No points found in FIT");
  }
  println!("Loaded {} points", gps_points.len());

  // bounding box
  let (mut min_lat, mut max_lat) = (f64::INFINITY, f64::NEG_INFINITY);
  let (mut min_lon, mut max_lon) = (f64::INFINITY, f64::NEG_INFINITY);
  for (lat, lon) in &gps_points {
    min_lat = min_lat.min(*lat);
    max_lat = max_lat.max(*lat);
    min_lon = min_lon.min(*lon);
    max_lon = max_lon.max(*lon);
  }
  let lat_pad = (max_lat - min_lat) * PADDING_FRAC;
  let lon_pad = (max_lon - min_lon) * PADDING_FRAC;
  min_lat -= lat_pad;
  max_lat += lat_pad;
  min_lon -= lon_pad;
  max_lon += lon_pad;

  // map image
  let map_image = image::open(MAP_FILE).context("open map image")?.to_rgba8();
  let (map_width, map_height) = (map_image.width(), map_image.height());

  let min_merc = lat_to_mercator(min_lat);
  let max_merc = lat_to_mercator(max_lat);
  let latlon_to_pixel = |lat: f64, lon: f64| -> (i32, i32) {
    let x = ((lon - min_lon) / (max_lon - min_lon) * (map_width as f64)).round() as i32;
    let merc = lat_to_mercator(lat);
    let y = ((max_merc - merc) / (max_merc - min_merc) * (map_height as f64)).round() as i32;
    (x, y)
  };

  // sample frames
  let n_points = gps_points.len();
  let step = (n_points as f64 / TARGET_FRAMES as f64).ceil() as usize;
  let step = if step == 0 { 1 } else { step };
  let sampled_indices: Vec<usize> = (0..n_points).step_by(step).collect();
  let frames_count = sampled_indices.len();
  println!("Frames: {}", frames_count);

  let sampled_pixels: Vec<(i32, i32)> = sampled_indices
    .iter()
    .map(|&i| latlon_to_pixel(gps_points[i].0, gps_points[i].1))
    .collect();

  // video writer
  let mut writer = {
    let size = core::Size::new(map_width as i32, map_height as i32);
    videoio::VideoWriter::new(
      OUTPUT_VIDEO,
      videoio::VideoWriter::fourcc('M', 'P', '4', 'V')?,
      FPS,
      size,
      true,
    )?
  };

  println!("Rendering video...");
  for (frame_i, &idx) in sampled_indices.iter().enumerate() {
    let mut frame_img: RgbaImage = map_image.clone();

    // draw trail
    if frame_i > 0 {
      for k in 0..frame_i {
        let (x0, y0) = sampled_pixels[k];
        let (x1, y1) = sampled_pixels[k + 1];
        draw_line_segment_mut(
          &mut frame_img,
          (x0 as f32, y0 as f32),
          (x1 as f32, y1 as f32),
          Rgba([220u8, 50u8, 50u8, 200u8]),
        );
      }
    }

    // marker
    let (mx, my) = sampled_pixels[frame_i];
    draw_filled_circle_mut(&mut frame_img, (mx, my), 6, Rgba([50, 220, 50, 255]));

    // overlay pace (OpenCV)
    let mut bgr_data: Vec<u8> = Vec::with_capacity((map_width * map_height * 3) as usize);
    for pixel in frame_img.pixels() {
      bgr_data.push(pixel[2]);
      bgr_data.push(pixel[1]);
      bgr_data.push(pixel[0]);
    }
    // let mut mat: opencv::boxed_ref::BoxedRef<'_, Mat> = Mat::from_slice(&bgr_data)?.reshape(3, map_height as i32)?;

    let mut mat = unsafe {
      Mat::new_size(
        Size::new(map_width as i32, map_height as i32),
        opencv::core::CV_8UC3,
      )?
    };
    mat.data_bytes_mut()?.copy_from_slice(&bgr_data);
    mat.data_bytes_mut()?.copy_from_slice(&bgr_data);

    // text bottom-right
    let text = &paces[idx];
    let font = imgproc::FONT_HERSHEY_SIMPLEX;
    let scale = 2.0;
    let thickness = 3;
    let text_size = imgproc::get_text_size(text, font, scale, thickness, &mut 0)?;
    let x = (map_width as i32) - text_size.width - 20;
    let y = (map_height as i32) - 20;
    imgproc::put_text(
      &mut mat,
      &format!("{}", text),
      core::Point::new(x, y),
      font,
      scale,
      core::Scalar::new(255.0, 255.0, 255.0, 0.0),
      thickness,
      imgproc::LINE_AA,
      false,
    )?;

    let distance = &distances[idx];
    imgproc::put_text(
      &mut mat,
      &format!("{:02} km.", distance / 1000.0),
      core::Point::new(20, y),
      font,
      scale,
      core::Scalar::new(255.0, 255.0, 255.0, 0.0),
      thickness,
      imgproc::LINE_AA,
      false,
    )?;

    writer.write(&mat)?;
  }

  writer.release()?;
  println!("Video saved: {}", OUTPUT_VIDEO);
  Ok(())
}
