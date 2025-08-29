use anyhow::{Context, Result};
use gpx::read;
use image::{Rgba, RgbaImage, imageops::FilterType};
use imageproc::drawing::{draw_filled_circle_mut, draw_line_segment_mut};
use opencv::{core, prelude::*, videoio};
// use reqwest::blocking::get;
use std::fs::File;
// use std::io::copy;

// ---------- CONFIG ----------
const GPX_FILE: &str = "source/run.gpx";
// const MAP_FILE: &str = "map2.png";
const OUTPUT_VIDEO: &str = "outputs/route.mp4";

// target frames for the final video (approx)
const TARGET_FRAMES: usize = 25000;
// fps for video
const FPS: f64 = 30.0;
// padding as fraction of bbox
const PADDING_FRAC: f64 = 0.05;
// static map settings
const MAP_SIZE_PIXELS: &str = "1280x1280"; // use "640x640" or "1280x1280" with scale=2
// const MAP_SCALE: i32 = 2; // 1 or 2 supported by Google Static Maps
// const MAP_TYPE: &str = "roadmap";
// ----------------------------

pub fn route_video() -> Result<()> {
  // 1) Parse GPX
  let file = File::open(GPX_FILE).context("opening GPX file")?;
  let gpx = read(file).context("parsing GPX")?;
  let mut gps_points: Vec<(f64, f64)> = Vec::new();
  for track in gpx.tracks {
    for segment in track.segments {
      for point in segment.points {
        gps_points.push((point.point().y(), point.point().x()));
      }
    }
  }
  if gps_points.is_empty() {
    anyhow::bail!("No points found in GPX");
  }
  println!("GPX points: {}", gps_points.len());

  // 2) Compute bounding box + padding
  let mut min_lat = f64::INFINITY;
  let mut max_lat = f64::NEG_INFINITY;
  let mut min_lon = f64::INFINITY;
  let mut max_lon = f64::NEG_INFINITY;
  for (lat, lon) in &gps_points {
    if *lat < min_lat {
      min_lat = *lat;
    }
    if *lat > max_lat {
      max_lat = *lat;
    }
    if *lon < min_lon {
      min_lon = *lon;
    }
    if *lon > max_lon {
      max_lon = *lon;
    }
  }
  let lat_pad = (max_lat - min_lat) * PADDING_FRAC;
  let lon_pad = (max_lon - min_lon) * PADDING_FRAC;
  min_lat -= lat_pad;
  max_lat += lat_pad;
  min_lon -= lon_pad;
  max_lon += lon_pad;

  println!("Lat bounds: {} -> {}", min_lat, max_lat);
  println!("Lon bounds: {} -> {}", min_lon, max_lon);

  // // 3) Compute center and approximate zoom for Google Static Maps
  // let center_lat = (min_lat + max_lat) / 2.0;
  // let center_lon = (min_lon + max_lon) / 2.0;

  // parse map size string like "1280x1280"
  let parts: Vec<&str> = MAP_SIZE_PIXELS.split('x').collect();
  let map_width: u32 = parts[0].parse().context("invalid map width")?;
  let map_height: u32 = parts[1].parse().context("invalid map height")?;

  // compute zoom using lon span heuristic and World-Mercator pixels per zoom level
  let lon_span = max_lon - min_lon;
  // avoid division by zero
  let lon_span = lon_span.max(1e-9);
  // world pixels at zoom z = 256 * 2^z
  // degrees per pixel = 360 / world_px => solve for zoom
  let approx_zoom = ((map_width as f64 * 360.0) / (lon_span * 256.0))
    .log2()
    .floor();
  let zoom = approx_zoom.clamp(0.0, 21.0) as i32;
  // let zoom = calculate_zoom(map_width, map_height, min_lat, max_lat, min_lon, max_lon);
  println!("Chosen zoom level: {}", zoom);
  // println!("Chosen zoom level: {}", zoom);

  // // 4) Build Static Maps URL and download
  // let api_key = "";

  // let url = format!(
  //   "https://maps.googleapis.com/maps/api/staticmap?center={},{}&zoom={}&size={}&scale={}&maptype={}&key={}",
  //   center_lat, center_lon, 18, MAP_SIZE_PIXELS, MAP_SCALE, MAP_TYPE, api_key
  // );

  // println!("Downloading map image...");
  // download_file(&url, MAP_FILE).context("download map")?;
  // println!("Saved map to {}", MAP_FILE);

  // 5) Load map as RGBA image and ensure expected size
  let mut map_image = image::open("bg.jpg").context("open map image")?.to_rgba8();
  if map_image.width() != map_width || map_image.height() != map_height {
    // if returned different size, resize to requested size
    map_image = image::imageops::resize(&map_image, map_width, map_height, FilterType::Lanczos3);
    println!("Resized map to {}x{}", map_width, map_height);
  }

  // 6) Prepare Mercator projection helpers
  fn lat_to_mercator(lat_deg: f64) -> f64 {
    let lat_rad = lat_deg.to_radians();
    ((std::f64::consts::PI / 4.0) + (lat_rad / 2.0)).tan().ln()
  }

  let min_merc = lat_to_mercator(min_lat);
  let max_merc = lat_to_mercator(max_lat);
  // let lon_span_merc = max_merc - min_merc; // used for Y mapping

  // closure: lat/lon -> pixel (x,y) in image coordinates
  let latlon_to_pixel = |lat: f64, lon: f64| -> (i32, i32) {
    // x linear in longitude
    let x = ((lon - min_lon) / (max_lon - min_lon) * (map_width as f64)).round() as i32;
    // y uses mercator
    let merc = lat_to_mercator(lat);
    // invert y because image y=0 at top
    let y = ((max_merc - merc) / (max_merc - min_merc) * (map_height as f64)).round() as i32;
    (x, y)
  };

  // 7) Downsample points to target frames
  let n_points = gps_points.len();
  let step = (n_points as f64 / TARGET_FRAMES as f64).ceil() as usize;
  let step = if step == 0 { 1 } else { step };
  let sampled_indices: Vec<usize> = (0..n_points).step_by(step).collect();
  let frames_count = sampled_indices.len();
  println!(
    "Original points: {}, sample step: {}, frames: {}",
    n_points, step, frames_count
  );

  // precompute pixel coords for sampled points (and original sequence for trail drawing)
  // We'll still draw the trail using the original sequence up to current sampled index,
  // but to reduce work we will use every Nth point when drawing the trail too (optional).
  let sampled_pixels: Vec<(i32, i32)> = sampled_indices
    .iter()
    .map(|&i| latlon_to_pixel(gps_points[i].0, gps_points[i].1))
    .collect();

  // 8) Prepare OpenCV VideoWriter
  let mut writer = {
    let size = core::Size::new(map_width as i32, map_height as i32);
    videoio::VideoWriter::new(
      OUTPUT_VIDEO,
      videoio::VideoWriter::fourcc('M', 'P', '4', 'V')?,
      FPS * 40.0,
      size,
      true,
    )?
  };

  // 9) Draw frames loop
  println!("Rendering frames...");
  for frame_i in 0..frames_count {
    // start from base map
    let mut frame_img: RgbaImage = map_image.clone();

    // draw trail: connect sampled pixels from 0..frame_i
    if frame_i > 0 {
      for k in 0..frame_i {
        let (x0, y0) = sampled_pixels[k];
        let (x1, y1) = sampled_pixels[k + 1];
        // line color: semi-transparent red-ish (we'll use full alpha)
        draw_line_segment_mut(
          &mut frame_img,
          (x0 as f32, y0 as f32),
          (x1 as f32, y1 as f32),
          Rgba([220u8, 50u8, 50u8, 200u8]),
        );
      }
    }

    // draw marker at current position
    let (mx, my) = sampled_pixels[frame_i];
    // draw filled circle (size depends on image dimensions)
    let marker_radius = ((map_width.max(map_height) as f32) / 160.0).max(4.0) as i32;
    draw_filled_circle_mut(
      &mut frame_img,
      (mx, my),
      marker_radius,
      Rgba([50, 220, 50, 255]),
    );

    // OPTIONAL: draw a small halo
    draw_filled_circle_mut(
      &mut frame_img,
      (mx, my),
      (marker_radius + 2).max(marker_radius + 1),
      Rgba([255, 255, 255, 64]),
    );

    // Convert RGBA image -> BGR Vec<u8> (opencv expects BGR for color video)
    let mut bgr_data: Vec<u8> = Vec::with_capacity((map_width * map_height * 3) as usize);
    for pixel in frame_img.pixels() {
      // pixel is [R, G, B, A]
      let r = pixel[0];
      let g = pixel[1];
      let b = pixel[2];
      // push in B, G, R order
      bgr_data.push(b);
      bgr_data.push(g);
      bgr_data.push(r);
    }

    // create Mat from slice
    // rows = height, cols = width, type = CV_8UC3
    let mat = Mat::from_slice(&bgr_data)?;
    let mat = mat.reshape(3, map_height as i32)?; // 3 channels
    writer.write(&mat)?;
  }

  writer.release()?;
  println!("Video written to {}", OUTPUT_VIDEO);
  Ok(())
}

// // simple blocking download helper
// fn download_file(url: &str, path: &str) -> Result<()> {
//   let resp = get(url).with_context(|| format!("requesting {}", url))?;
//   if !resp.status().is_success() {
//     anyhow::bail!("Failed to download map: HTTP {}", resp.status());
//   }
//   let mut file = File::create(path).context("create file")?;
//   let mut content = resp;
//   copy(&mut content, &mut file).context("copy response to file")?;
//   Ok(())
// }

// fn calculate_zoom(
//   map_width: u32,
//   map_height: u32,
//   lat_min: f64,
//   lat_max: f64,
//   lon_min: f64,
//   lon_max: f64,
// ) -> i32 {
//   // constants
//   let tile_size = 256.0;

//   // longitude-based zoom
//   let lon_span = lon_max - lon_min;
//   let zoom_lon = ((map_width as f64 * 360.0) / (lon_span * tile_size)).log2();

//   // latitude-based zoom (convert lat to mercator y)
//   let lat_rad_min = lat_min.to_radians();
//   let lat_rad_max = lat_max.to_radians();
//   let y_min =
//     (1.0 - (lat_rad_min.tan() + 1.0 / lat_rad_min.cos()).ln() / std::f64::consts::PI) / 2.0;
//   let y_max =
//     (1.0 - (lat_rad_max.tan() + 1.0 / lat_rad_max.cos()).ln() / std::f64::consts::PI) / 2.0;
//   let lat_span = (y_max - y_min).abs();

//   let zoom_lat = ((map_height as f64) / (lat_span * tile_size)).log2();

//   // choose the smaller zoom so the full route fits
//   let approx_zoom = zoom_lon.min(zoom_lat).floor();
//   approx_zoom.clamp(0.0, 21.0) as i32
// }
